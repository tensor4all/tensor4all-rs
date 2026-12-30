//! Collections of eagerly projected [`SubDomainTreeTN`] patches.

mod builder;
pub(crate) mod coverage;
pub(crate) mod derived;
mod evaluate;
mod group_sum;
mod groups;
mod lanes_add;
mod lanes_contract;
mod lanes_map;
mod lanes_patch_distances;
mod lanes_refine_restrict;
mod lanes_scale_axpby;
mod lanes_summaries;
pub(crate) use lanes_summaries::treetn_inner_scalar_on_session;
mod lanes_truncate;
mod map;
mod materialize;
mod patch_distances;
mod restrict;
mod sum;
mod summaries;
mod truncation_report;
mod warm_start;

pub use derived::{DerivationKind, DerivedRegion, DerivedTag};
pub use group_sum::ApproximateGroupSum;
pub(crate) use group_sum::GroupSumMethod;
pub(crate) use lanes_map::PatchRunner;
pub use lanes_patch_distances::patch_distances_borrowed_on_lanes;
pub use lanes_truncate::{
    truncate_adaptive_on_lanes, truncate_adaptive_on_session,
    truncate_adaptive_with_budget_sites_on_lanes, truncate_adaptive_with_budget_sites_on_session,
    truncate_adaptive_with_reference_on_lanes, truncate_adaptive_with_report_on_lanes,
    truncate_adaptive_with_report_on_session,
};
pub use patch_distances::{patch_distances_borrowed, KeySet};
pub use sum::PartitionedSumOptions;
pub use truncation_report::{PartitionTruncationReport, PatchTruncation};

pub(crate) use coverage::{
    canonicalize_coverage, derive_contraction_coverage, disjoint_cover, ensure_covered,
    first_uncovered_in, intersect_coverages, projector_covered_by, projector_covered_by_disjoint,
    refine_coverage, validate_coverage,
};
pub(crate) use derived::{
    canonicalize_derived_regions, derived_region_error, ensure_contraction_derived_allowed,
    ensure_disjoint_from_derived, ensure_no_derived_regions, validate_derived_regions,
};
pub(crate) use evaluate::PatchLocator;
pub(crate) use lanes_add::{
    group_patch_keys, resolve_item_sites, template_site_positions, LogicalKey,
};
pub(crate) use lanes_contract::{compare_by_positions, output_site_positions};

use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::fmt::Debug;
use std::hash::Hash;

use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::index::{has_overlapping_pair, sets_overlap, ProjectorIndex};
use crate::projector::{canonical_index_cmp, Projector};
use crate::subdomain_tree_tn::{
    contraction_output_site_indices, ensure_center, ensure_same_dtype, ensure_same_topology,
    ensure_same_tree_structure, sort_by_patch_order, validate_contraction_options,
    validate_contraction_site_assignment, validate_group_sum_options, validate_truncation_options,
    SubDomainTreeTN,
};
use tensor4all_core::{
    AnyScalar, DynIndex, TensorErrorType, TensorIndex, TensorVectorSpace, TensorVectorSpaceError,
};
use tensor4all_treetn::{
    contraction::ContractionOptions, ExactSum, SumEngine, TreeTN, TruncationOptions,
};

/// Options of [`PartitionedTreeTN::contract`] and
/// [`PartitionedTreeTN::contract_selected`]: how each patch pair is
/// contracted, and how the contributions to one output projector are summed.
///
/// A plain [`ContractionOptions`] converts into this type with
/// [`GroupSum::Exact(SumEngine::Binary)`](GroupSum::Exact) and
/// [`DEFAULT_GROUP_SUM_LIMIT_BYTES`].
///
/// # Exact patch pairs
///
/// When every link of either operand of a patch pair has dimension one, that
/// pair is contracted locally and exactly, without factorization or truncation.
/// This includes trees without links. The site tensors are arbitrary: signs,
/// phases, dense local matrices, singular projectors, and copy tensors need no
/// identity, unitarity, or invertibility assumption. The pair inherits the
/// other operand's dimensions on every retained link. With Zipup, site-free
/// subtrees are absorbed by exact local contractions following the same
/// topology plan as compressed Zipup; Fit and SRC retain the input topology.
/// Exact and compressed contributions therefore share one output tree in a
/// mixed call. If a single contribution to an output projector exceeds
/// `contraction.max_bond_dim`, it is truncated once with `contraction`'s
/// truncation settings before returning; already-bounded single contributions
/// (`max_bond_dim() <= cap`, or `max_bond_dim: None`) are returned without
/// further factorization or truncation.
/// Pairs where both operands are full (neither carrying implicit-identity
/// nodes) and have a link dimension above one use the requested contraction
/// method as usual. When either operand carries implicit-identity nodes,
/// touched nodes are contracted exactly and only the touched edges are
/// truncated under `contraction`'s `max_bond_dim` and `svd_policy` (`method`
/// is not consulted).
///
/// # Scalar-prefactor patches
///
/// When a unit-bond operand acts as a scalar multiple of the identity on the
/// other operand (every node tensor is either a scalar on empty site legs or
/// `c_v * delta(s_in, s_out)` on a contracted/output site pair), [`PartitionedTreeTN::contract`],
/// [`PartitionedTreeTN::contract_selected`], [`PartitionedTreeTN::contract_on_lanes`],
/// and [`PartitionedTreeTN::contract_selected_on_lanes`] multiply the product of
/// the per-node scalars into a single tensor of the other operand via
/// [`TreeTN::scale_mut`] / [`TreeTN::scale_mut_on_session`] after reindexing
/// `s_in` to `s_out`. On single-site nodes `s_in` is renamed to `s_out` in
/// place (avoiding per-node bond transposes so only the single scaled tensor
/// is touched); on multi-site nodes `s_out` is placed in `contract_local_exact`'s
/// surviving-site order so `node_site_indices` and `PatchOrderKey` match
/// `contract_local_exact` for both operand orders. This preserves the other
/// operand's link dimensions without contracting the full network, matches the
/// dense reference to rounding (while pairs where both operands have
/// `max_bond_dim() > 1` stay bit-identical), and contracting two such prefactor
/// operands yields a scalar-prefactor patch with the product of their scalars.
///
/// Because scalar-prefactor patches use the existing [`SubDomainTreeTN`]
/// representation with no separate patch kind, non-contraction operations such
/// as [`PartitionedTreeTN::add`], [`PartitionedTreeTN::add_truncated`],
/// [`SubDomainTreeTN::truncate`], and [`PartitionedTreeTN::refine_to`] handle
/// them through standard [`TreeTN`] operations whenever their site spaces and
/// dtypes match. Adding an operator prefactor patch `(s_in, s_out)` to a state
/// patch `(s_in)` is refused with [`PartitionedTreeTNError::SiteIndexMismatch`].
/// Standalone [`SubDomainTreeTN::contract`] and adaptive contraction probes
/// (`contract_adaptive*`) keep their compressed-pair policy rather than taking
/// this partition fast path.
///
/// A single contribution is returned without further truncation unless its bond
/// dimension exceeds `contraction.max_bond_dim`, in which case it is truncated
/// once with `contraction`'s policy. Multiple contributions to one output
/// projector are summed according to [`Self::group_sum`] (default:
/// [`GroupSum::Exact(SumEngine::Binary)`](GroupSum::Exact), which sums exactly
/// and truncates once with `contraction`'s policy), including exact patch pairs.
///
/// # Summing contributions
///
/// Several patch pairs can contribute to the same output projector. Their
/// sum is controlled by [`Self::group_sum`] (default:
/// [`GroupSum::Exact(SumEngine::Binary)`](GroupSum::Exact)).
///
/// - Under [`GroupSum::Exact`], the contributions are summed exactly with the
///   chosen [`SumEngine`] and then truncated once with the truncation settings
///   of `contraction`.
/// - Under [`GroupSum::Pairwise`], the contributions are reduced pairwise in
///   the chosen [`PairwiseSumOrder`](tensor4all_treetn::PairwiseSumOrder),
///   truncating after each add with the cutoff and `max_bond_dim` of
///   `contraction`. The cutoff bounds each individual add, not the total sum.
/// - Under [`GroupSum::FitWithPairwiseSeed`], a truncated pairwise reduction
///   builds the seed and variational fit sweeps refine it against all original
///   contributions using the cutoff and `max_bond_dim` of `contraction`.
/// - Under [`GroupSum::ExactUpTo`], each group is summed by its number of
///   contributions: exactly, as under [`GroupSum::Exact`], when it has at
///   most `max_terms`, and with the [`ApproximateGroupSum`] method `beyond`
///   when it has more.
///
/// Before building any group sum, every group of two or more contributions is
/// checked against `group_sum_limit_bytes`. A single contribution is returned
/// unchanged regardless of `group_sum`.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     GroupSum, PairwiseSumOrder, PartitionedContractionOptions, DEFAULT_GROUP_SUM_LIMIT_BYTES,
/// };
/// use tensor4all_treetn::{contraction::ContractionOptions, SumEngine};
///
/// let default = PartitionedContractionOptions::default();
/// assert_eq!(default.group_sum, GroupSum::Exact(SumEngine::Binary));
/// assert_eq!(default.group_sum_limit_bytes, DEFAULT_GROUP_SUM_LIMIT_BYTES);
/// let plain = PartitionedContractionOptions::from(ContractionOptions::default());
/// assert_eq!(plain.group_sum, GroupSum::Exact(SumEngine::Binary));
/// assert_eq!(plain.group_sum_limit_bytes, default.group_sum_limit_bytes);
///
/// let nary = PartitionedContractionOptions {
///     group_sum: GroupSum::Exact(SumEngine::Nary),
///     ..ContractionOptions::default().into()
/// };
/// assert_eq!(nary.group_sum, GroupSum::Exact(SumEngine::Nary));
///
/// let approx = PartitionedContractionOptions {
///     group_sum: GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced),
///     ..ContractionOptions::default().into()
/// };
/// assert_eq!(
///     approx.group_sum,
///     GroupSum::FitWithPairwiseSeed {
///         order: PairwiseSumOrder::Balanced,
///         sweeps: 1,
///     }
/// );
/// ```
#[derive(Debug, Clone)]
pub struct PartitionedContractionOptions {
    /// How pairs without an all-dimension-one operand are contracted, the
    /// truncation of any single unit-bond contribution whose bond dimension
    /// exceeds `max_bond_dim` (full truncation for full pairs; targeted
    /// truncation for implicit-identity pairs), and the truncation settings
    /// applied when summing multiple contributions to one output projector.
    pub contraction: ContractionOptions,
    /// Deprecated: use [`Self::group_sum`] instead.
    ///
    /// When [`Self::group_sum`] is left at its default
    /// (`GroupSum::Exact(SumEngine::Binary)`) and `sum_engine` is set to a
    /// non-default [`SumEngine`], that exact engine is used for backwards
    /// compatibility.
    #[deprecated(note = "use `group_sum` instead")]
    pub sum_engine: SumEngine,
    /// How multiple contributions to one output projector are summed.
    ///
    /// Defaults to [`GroupSum::Exact(SumEngine::Binary)`](GroupSum::Exact).
    /// The single-contribution fast path (a group of one contribution) is
    /// unaffected by this setting.
    pub group_sum: GroupSum,
    /// Largest estimated size, in bytes, of the group sum (or pairwise seed)
    /// for one output projector.
    ///
    /// The estimate is [`TreeTN::estimate_exact_sum_bytes`]. Every group of
    /// two or more contributions is checked after the pairwise contractions
    /// and before any sum is built; a larger estimate returns
    /// [`PartitionedTreeTNError::GroupSumLimit`]. A group of one contribution
    /// is never checked. `usize::MAX` disables the check.
    ///
    /// - Under [`GroupSum::Exact`], this bounds the exact sum built before the
    ///   single group truncation.
    /// - Under [`GroupSum::Pairwise`] and [`GroupSum::FitWithPairwiseSeed`],
    ///   this bounds the pairwise seed (whose bond dimension is at most the
    ///   sum of the contribution bond dimensions); a group whose seed estimate
    ///   exceeds the limit is refused with
    ///   [`PartitionedTreeTNError::GroupSumLimit`] rather than falling back to
    ///   an exact sum.
    /// - Under [`GroupSum::ExactUpTo`], each group is checked as under the
    ///   method its number of contributions selects.
    ///
    /// The limit bounds the built sum, not peak memory. With a
    /// [`SumEngine::NaryWithin`] limit at or above this one, every sum within
    /// this limit is built with [`SumEngine::Nary`]. See
    /// [`DEFAULT_GROUP_SUM_LIMIT_BYTES`] for both, with a rule for choosing the
    /// limit from a memory budget.
    ///
    /// Defaults to [`DEFAULT_GROUP_SUM_LIMIT_BYTES`] (4 GiB).
    pub group_sum_limit_bytes: usize,
}

/// How multiple contributions to one output projector are summed in
/// [`PartitionedTreeTN::contract`], [`PartitionedTreeTN::contract_selected`],
/// and their `_on_lanes` variants.
///
/// [`PartitionedTreeTN::sum`] and its `_on_lanes` variant use it in the same
/// way: the contributions to a projector are the patches that the terms hold
/// under it, and the cutoff and `max_bond_dim` come from
/// [`PartitionedSumOptions::truncation`].
///
/// The single-contribution fast path (a group of one contribution) is
/// unaffected by this setting and returns that contribution unchanged. Groups
/// containing implicit-identity nodes fall back to exact summation followed by
/// truncation.
///
/// # Cost and accuracy
///
/// - [`Self::Exact`] builds the untruncated direct sum (bond up to the sum of
///   contribution bonds) and truncates once.
/// - [`Self::Pairwise`] keeps intermediate bonds bounded by truncating after
///   each add; the cutoff bounds one add, not the total sum.
/// - [`Self::FitWithPairwiseSeed`] builds a truncated pairwise seed and refines
///   it against all original contributions with variational sweeps; it is the
///   recommended approximate path when summing many contributions.
/// - [`Self::ExactUpTo`] sums groups of at most `max_terms` contributions as
///   [`Self::Exact`] does and larger groups with an [`ApproximateGroupSum`],
///   so the bond of a sum built before truncation stays bounded by the
///   contributions of at most `max_terms` terms, or by the approximate
///   method's bound.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{GroupSum, PairwiseSumOrder, SumEngine};
///
/// assert_eq!(GroupSum::default(), GroupSum::Exact(SumEngine::Binary));
/// let fit = GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Balanced);
/// assert_eq!(
///     fit,
///     GroupSum::FitWithPairwiseSeed {
///         order: PairwiseSumOrder::Balanced,
///         sweeps: 1,
///     }
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSum {
    /// Exact sum followed by a single truncation.
    ///
    /// This is the default (`GroupSum::Exact(SumEngine::default())`),
    /// preserving existing behavior.
    Exact(SumEngine),
    /// Pairwise reduction that truncates after each add using the cutoff and
    /// `max_bond_dim` from [`PartitionedContractionOptions::contraction`].
    ///
    /// The cutoff bounds each individual add, not the total sum.
    Pairwise {
        /// Reduction order (`Sequential` or `Balanced`).
        order: tensor4all_treetn::PairwiseSumOrder,
    },
    /// Pairwise truncated seed followed by variational fit sweeps against all
    /// original contributions, using the cutoff and `max_bond_dim` from
    /// [`PartitionedContractionOptions::contraction`].
    FitWithPairwiseSeed {
        /// Reduction order for the initial pairwise seed.
        order: tensor4all_treetn::PairwiseSumOrder,
        /// Number of full fit sweeps (default: `1` via
        /// [`Self::fit_with_pairwise_seed`]).
        sweeps: usize,
    },
    /// Exact sum, as [`Self::Exact`], for a group of at most `max_terms`
    /// contributions; the approximate sum `beyond` for a larger group.
    ///
    /// The choice is made for each output projector of one call. The bound is
    /// inclusive: a group of exactly `max_terms` contributions is summed
    /// exactly. A `max_terms` below two sends every summed group to `beyond`. Like
    /// [`Self::Pairwise`] and [`Self::FitWithPairwiseSeed`], this variant
    /// requires a relative SVD policy, and uniform merge-refine refuses it.
    ExactUpTo {
        /// Largest number of contributions summed exactly (inclusive).
        max_terms: usize,
        /// Engine of the exact sums.
        engine: SumEngine,
        /// Sum of a group with more than `max_terms` contributions.
        beyond: ApproximateGroupSum,
    },
}

impl Default for GroupSum {
    fn default() -> Self {
        Self::Exact(SumEngine::default())
    }
}

impl From<SumEngine> for GroupSum {
    fn from(engine: SumEngine) -> Self {
        Self::Exact(engine)
    }
}

impl GroupSum {
    /// Recommended approximate group sum: pairwise seed in `order` followed by
    /// one variational fit sweep (`sweeps = 1`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::{GroupSum, PairwiseSumOrder};
    ///
    /// assert_eq!(
    ///     GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
    ///     GroupSum::FitWithPairwiseSeed {
    ///         order: PairwiseSumOrder::Sequential,
    ///         sweeps: 1,
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn fit_with_pairwise_seed(order: tensor4all_treetn::PairwiseSumOrder) -> Self {
        Self::FitWithPairwiseSeed { order, sweeps: 1 }
    }
}

impl PartitionedContractionOptions {
    /// Resolve the effective [`GroupSum`], honoring a non-default deprecated
    /// `sum_engine` when `group_sum` is left at its default.
    #[allow(deprecated)]
    pub(crate) fn resolved_group_sum(&self) -> GroupSum {
        if self.group_sum == GroupSum::default() && self.sum_engine != SumEngine::default() {
            GroupSum::Exact(self.sum_engine)
        } else {
            self.group_sum
        }
    }
}

impl Default for PartitionedContractionOptions {
    fn default() -> Self {
        ContractionOptions::default().into()
    }
}

impl From<ContractionOptions> for PartitionedContractionOptions {
    #[allow(deprecated)]
    fn from(contraction: ContractionOptions) -> Self {
        Self {
            contraction,
            sum_engine: SumEngine::Binary,
            group_sum: GroupSum::default(),
            group_sum_limit_bytes: DEFAULT_GROUP_SUM_LIMIT_BYTES,
        }
    }
}

/// A patch pair of a partition contraction with its contracted contribution.
pub(crate) type ContractedPair<'a, V> = (
    &'a SubDomainTreeTN<V>,
    &'a SubDomainTreeTN<V>,
    SubDomainTreeTN<V>,
);

/// A compatible pair and its predicted output projector, without contraction.
pub(crate) type PlannedPair<'a, V> = (&'a SubDomainTreeTN<V>, &'a SubDomainTreeTN<V>, Projector);

/// The patch templates of a contraction with its output site space.
pub(crate) type ContractionPreparation<'a, V> = (
    &'a SubDomainTreeTN<V>,
    &'a SubDomainTreeTN<V>,
    Vec<DynIndex>,
);

#[cfg(test)]
thread_local! {
    /// Numeric pair attempts in partition contraction and adaptive groups;
    /// planning pairs alone does not advance this counter. A contraction on
    /// lanes or on a session adds its pairs on the thread that called it.
    pub(crate) static CONTRACTED_PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Largest number of atoms that [`PartitionedTreeTN::add`],
/// [`PartitionedTreeTN::add_truncated`], [`PartitionedTreeTN::sum`],
/// [`PartitionedTreeTN::contract`],
/// [`crate::contract_adaptive`], and [`crate::contract_adaptive_selected`]
/// refine onto automatically.
///
/// The non-adaptive methods refine operands whose patch layouts overlap without being
/// equal onto a layout of disjoint projectors, the atoms: the common
/// refinement of the operands' layouts for `add` and `sum`, and for `contract`
/// the common refinement of each operand's filtered output projectors ordered by
/// logical `(node, side, axis)` position. A refined operand holds at most its
/// patch count times the number of atoms. When the atoms would exceed this
/// limit, those methods return [`PartitionedTreeTNError::RefinementTooLarge`]
/// before refining anything.
///
/// Adaptive contraction checks the common refinement of the overlapping
/// **output** projectors after selecting original pair keys, excluding
/// uncovered cells. Disjoint selected output layouts need no refinement and are
/// not limited by this constant. The bound limits layout expansion, not tensor
/// bytes or the number of input pairs; adaptive rank-triggered splitting has
/// its separate patching policy.
///
/// The explicit [`PartitionedTreeTN::common_refinement`] and
/// [`PartitionedTreeTN::refine_to`] are not limited. To combine operands
/// that need more atoms, refine them explicitly: operands with equal layouts
/// are combined without a further refinement. When operands fix disjoint
/// uncontracted site indices, refine each operand onto its own per-side layout
/// before contracting. For adaptive selected calls, explicit operand refinement
/// changes the original keys that `wanted` must name; select the intended
/// refined pair keys explicitly.
///
/// # Where the number comes from
///
/// 4096 is a policy bound, not a measured one. The design issue (#1095) asked for a
/// default small enough to be obviously safe ("thousands of atoms") and for the
/// error to name both numbers; 4096 is the smallest power of two above that
/// range, so the check stays a single comparison. The value says nothing about
/// what the crate can hold: an operand refined onto that many atoms holds 4096
/// patches per patch it started with, which is why the automatic path stops
/// there and the explicit [`PartitionedTreeTN::refine_to`] does not.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
///     AUTOMATIC_REFINEMENT_LIMIT,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// // `{a=0}` against `{}` needs one atom per coordinate of `a`.
/// let a = DynIndex::new_dyn(AUTOMATIC_REFINEMENT_LIMIT + 1);
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![a.clone()], vec![1.0_f64; a.dim])?],
///     vec![0usize],
/// )?;
/// let whole = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree.clone())?)?;
/// let part = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
///     tree,
///     Projector::from_pairs([(a.clone(), 0)])?,
/// )?)?;
/// assert!(matches!(
///     whole.add(&part),
///     Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit })
///         if atoms == AUTOMATIC_REFINEMENT_LIMIT + 1 && limit == AUTOMATIC_REFINEMENT_LIMIT
/// ));
///
/// // The explicit refinement is not limited.
/// let atoms = PartitionedTreeTN::common_refinement(&[&whole, &part])?;
/// assert_eq!(atoms.len(), AUTOMATIC_REFINEMENT_LIMIT + 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const AUTOMATIC_REFINEMENT_LIMIT: usize = 4096;

/// Default `group_sum_limit_bytes` of [`PartitionedContractionOptions`],
/// [`PartitionedSumOptions`] and [`PatchingOptions`](crate::PatchingOptions):
/// 4 GiB, or `usize::MAX` where `usize` cannot represent 4 GiB.
///
/// A group is a set of patches that one routine sums exactly: the
/// contributions to one output projector in [`PartitionedTreeTN::contract`],
/// [`PartitionedTreeTN::contract_selected`] and
/// [`contract_adaptive`](crate::contract_adaptive), or the equal-key patches in
/// [`PartitionedTreeTN::sum`] and
/// [`add_with_patching`](crate::add_with_patching). Before forming a
/// group sum, these routines estimate its size with
/// [`TreeTN::estimate_exact_sum_bytes`] and return
/// [`PartitionedTreeTNError::GroupSumLimit`] when the estimate exceeds the
/// limit. A group of one patch is never checked, and `usize::MAX` disables the
/// check.
///
/// # Peak memory
///
/// The limit bounds the built group sum, not peak memory. The add chain of
/// [`SumEngine::Binary`] holds two partial sums at its last add, and the
/// truncation that follows the sum needs a transient on top of it, measured in
/// tensor4all/tensor4all-rs#1107 at 0.65 to 3.8 times the built sum (see
/// [`SumEngine`]). The peak of one group can therefore be several times the
/// limit, and the operands, the other groups and, for a contraction, the
/// pairwise contributions are held as well. To keep one group within a memory
/// budget, set the limit to the budget divided by that multiplier: up to about
/// 5 by these figures, the sum itself plus a transient of 3.8 times it.
///
/// # Relation to `SumEngine::NaryWithin`
///
/// [`SumEngine::NaryWithin`] compares the same estimate with its own
/// `limit_bytes`, but only to choose how a sum is built: above that limit the
/// sum is built with the add chain instead. The group-sum limit refuses the
/// sum. A `NaryWithin` limit at or above the group-sum limit therefore acts as
/// [`SumEngine::Nary`] on every sum that is built.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     PartitionedContractionOptions, PatchingOptions, DEFAULT_GROUP_SUM_LIMIT_BYTES,
/// };
///
/// assert_eq!(
///     DEFAULT_GROUP_SUM_LIMIT_BYTES,
///     usize::try_from(4_u64 << 30).unwrap_or(usize::MAX)
/// );
/// assert_eq!(PatchingOptions::default().group_sum_limit_bytes, DEFAULT_GROUP_SUM_LIMIT_BYTES);
/// assert_eq!(
///     PartitionedContractionOptions::default().group_sum_limit_bytes,
///     DEFAULT_GROUP_SUM_LIMIT_BYTES
/// );
/// ```
pub const DEFAULT_GROUP_SUM_LIMIT_BYTES: usize = if usize::BITS > 32 {
    4 << 30
} else {
    usize::MAX
};

/// A collection of pairwise-disjoint, eagerly masked TreeTN patches.
///
/// All patches in one collection have the same named topology, exact full
/// site-index assignment at every node, and one homogeneous scalar dtype.
/// Projector keys are immutable through this type; use [`Self::insert`] or
/// [`Self::append`] for validated transactional updates.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let data = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
///     vec![0usize],
/// )?;
/// let patch = SubDomainTreeTN::new(data, Projector::from_pairs([(site, 0)])?)?;
/// let partition = PartitionedTreeTN::from_subdomain(patch)?;
/// assert_eq!(partition.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct PartitionedTreeTN<V = usize>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    data: FxHashMap<Projector, SubDomainTreeTN<V>>,
    coverage: Option<Vec<Projector>>,
    derived_regions: Vec<DerivedRegion>,
    site_indices: Option<Vec<DynIndex>>,
}

pub(crate) fn extract_ordered_site_indices<V>(patch: &SubDomainTreeTN<V>) -> Vec<DynIndex>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut node_names = patch.data().node_names();
    node_names.sort();
    let mut full_indices = Vec::new();
    for name in &node_names {
        if let Some(site_indices) = patch.data().node_site_indices(name) {
            full_indices.extend(site_indices);
        }
    }
    full_indices
}

fn ensure_site_indices_match(expected: &[DynIndex], actual: &[DynIndex]) -> Result<()> {
    if expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual)
            .all(|(left, right)| left == right && left.dim == right.dim)
    {
        Ok(())
    } else {
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    }
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Create an empty partition.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::PartitionedTreeTN;
    ///
    /// let partition = PartitionedTreeTN::<usize>::new();
    /// assert!(partition.is_empty());
    /// ```
    pub fn new() -> Self {
        Self {
            data: FxHashMap::default(),
            coverage: None,
            derived_regions: Vec::new(),
            site_indices: None,
        }
    }

    pub(crate) fn site_indices_opt(&self) -> Option<&[DynIndex]> {
        self.site_indices.as_deref()
    }

    pub(crate) fn with_site_indices_if_none(mut self, site_indices: Option<&[DynIndex]>) -> Self {
        if self.site_indices.is_none()
            && let Some(indices) = site_indices
        {
            self.site_indices = Some(indices.to_vec());
        }
        self
    }

    /// Return the canonicalized derived-region records attached to this partition.
    ///
    /// Entries are sorted deterministically by `target` using
    /// `Projector::canonical_cmp`. When empty, every operation behaves
    /// bit-for-bit identically to a partition with no derived-region metadata.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::PartitionedTreeTN;
    ///
    /// let empty = PartitionedTreeTN::<usize>::new();
    /// assert!(empty.derived_regions().is_empty());
    /// ```
    pub fn derived_regions(&self) -> &[DerivedRegion] {
        &self.derived_regions
    }

    /// Return a partition with all derived-region records matching `tag` removed.
    ///
    /// Stored patches, [`Self::coverage`], and derived regions with other tags
    /// are preserved unchanged. Dropping a derived tag without first storing or
    /// recomputing the patch data for those regions causes subsequent reads to
    /// treat them as exact zeros (inside coverage).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DynIndex;
    /// use tensor4all_partitionedtreetn::{
    ///     DerivationKind, DerivedRegion, DerivedTag, PartitionedTreeTN, Projector,
    /// };
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let p = PartitionedTreeTN::<usize>::new()
    ///     .with_derived_regions(vec![DerivedRegion {
    ///         target: Projector::from_pairs([(x.clone(), 1)])?,
    ///         sources: vec![Projector::from_pairs([(x, 0)])?],
    ///         tag: DerivedTag(7),
    ///         tag_name: "mirror".to_string(),
    ///         kind: DerivationKind::Exact,
    ///     }])?;
    /// assert!(p.without_derived_tag(DerivedTag(7)).derived_regions().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn without_derived_tag(mut self, tag: DerivedTag) -> Self {
        self.derived_regions.retain(|region| region.tag != tag);
        self
    }

    /// Attach a canonicalized derived-region list without re-validating.
    pub(crate) fn with_canonical_derived_regions(
        mut self,
        derived_regions: Vec<DerivedRegion>,
    ) -> Self {
        self.derived_regions = canonicalize_derived_regions(derived_regions);
        self
    }

    /// Return the region on which this partition is defined, or `None` when it
    /// is defined everywhere.
    ///
    /// Inside the returned coverage, an absent patch is an exact zero; outside
    /// it, the value is unknown (uncomputed). When `None`, every absent patch
    /// is an exact zero. The returned slice is in deterministic canonical order
    /// with no duplicates. Coverage is preserved by `Clone`; `PartitionedTreeTN`
    /// does not implement `PartialEq`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DynIndex;
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector};
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let p0 = Projector::from_pairs([(x, 0)])?;
    /// let empty = PartitionedTreeTN::<usize>::new();
    /// assert_eq!(empty.coverage(), None);
    ///
    /// let covered = empty.with_coverage(vec![p0.clone()])?;
    /// assert_eq!(covered.coverage(), Some(&[p0][..]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn coverage(&self) -> Option<&[Projector]> {
        self.coverage.as_deref()
    }

    /// Remove any explicit coverage, so absent patches read as exact zeros
    /// everywhere (`coverage()` becomes `None`).
    ///
    /// Use this before a mapping that changes the site space, which otherwise
    /// returns [`PartitionedTreeTNError::CoverageSiteSpaceChanged`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DynIndex;
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let p0 = Projector::from_pairs([(site, 0)])?;
    /// let covered = PartitionedTreeTN::<usize>::new().with_coverage(vec![p0])?;
    /// assert!(covered.coverage().is_some());
    /// assert_eq!(covered.clear_coverage().coverage(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn clear_coverage(mut self) -> Self {
        self.coverage = None;
        self
    }

    /// Attach a canonicalized coverage list without re-validating.
    pub(crate) fn with_canonical_coverage(mut self, coverage: Option<Vec<Projector>>) -> Self {
        self.coverage = coverage.map(canonicalize_coverage);
        self
    }

    /// Return the number of stored patches.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Return whether no patches are stored.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Get the patch stored under an exact projector key.
    ///
    /// Inspects only stored patches; see [`Self::derived_regions`] for unstored
    /// derived subdomains.
    pub fn get(&self, projector: &Projector) -> Option<&SubDomainTreeTN<V>> {
        self.data.get(projector)
    }

    /// Return whether an exact projector key is present.
    ///
    /// Inspects only stored patches; see [`Self::derived_regions`] for unstored
    /// derived subdomains.
    pub fn contains(&self, projector: &Projector) -> bool {
        self.data.contains_key(projector)
    }
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Set the region on which this partition is defined.
    ///
    /// Inside `coverage`, an absent patch is an exact zero; outside it, the
    /// value is unknown (uncomputed). The stored list is canonicalized in
    /// deterministic order with duplicates removed.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorIndexNotFound`] when a
    /// coverage projector fixes an index absent from a non-empty partition's
    /// site space, [`PartitionedTreeTNError::SiteIndexMismatch`] when a
    /// coverage index dimension differs from the partition's site space,
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] when a
    /// coordinate is out of bounds, [`PartitionedTreeTNError::OutsideCoverage`]
    /// when an existing stored patch lies outside `coverage`, or a typed
    /// TreeTN/validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone()], vec![1.0_f64, 0.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p0 = Projector::from_pairs([(x, 0)])?;
    /// let partition = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone())?)?
    ///     .with_coverage(vec![p0.clone(), p0.clone()])?;
    /// assert_eq!(partition.coverage(), Some(&[p0][..]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_coverage(mut self, coverage: Vec<Projector>) -> Result<Self> {
        self.validate_contents()?;
        let canonical = canonicalize_coverage(coverage);
        let site_indices = if let Some(template) = self.data.values().next() {
            let (sites, _) = template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?;
            Some(sites)
        } else {
            None
        };
        validate_coverage(&canonical, site_indices.as_deref(), self.data.keys())?;
        for region in &self.derived_regions {
            ensure_covered(&region.target, Some(&canonical))?;
        }
        self.coverage = Some(canonical);
        Ok(self)
    }

    /// Attach derived-region metadata to this partition.
    ///
    /// Entries are canonicalized deterministically by `target`
    /// (`Projector::canonical_cmp`) with each entry's `sources` canonicalized.
    /// Every `target` must be disjoint from all stored patches, disjoint from
    /// all other derived `target`s, and inside [`Self::coverage`] when coverage
    /// is explicit.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorIndexNotFound`] when a target
    /// or source projector fixes an index absent from a non-empty partition's
    /// site space, [`PartitionedTreeTNError::SiteIndexMismatch`] when an index
    /// dimension differs, [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`]
    /// when a coordinate is out of bounds,
    /// [`PartitionedTreeTNError::OverlappingProjectors`] when a derived target
    /// overlaps a stored patch or another derived target,
    /// [`PartitionedTreeTNError::OutsideCoverage`] when a derived target lies
    /// outside an explicit [`Self::coverage`], or a typed TreeTN/validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     DerivationKind, DerivedRegion, DerivedTag, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone()], vec![1.0_f64, 0.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p0 = Projector::from_pairs([(x.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(x, 1)])?;
    /// let partition = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, p0.clone())?)?
    ///     .with_derived_regions(vec![DerivedRegion {
    ///         target: p1,
    ///         sources: vec![p0],
    ///         tag: DerivedTag(1),
    ///         tag_name: "mirror".to_string(),
    ///         kind: DerivationKind::Exact,
    ///     }])?;
    /// assert_eq!(partition.derived_regions().len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_derived_regions(mut self, regions: Vec<DerivedRegion>) -> Result<Self> {
        self.validate_contents()?;
        let canonical = canonicalize_derived_regions(regions);
        let site_indices = if let Some(template) = self.data.values().next() {
            let (sites, _) = template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?;
            Some(sites)
        } else {
            None
        };
        validate_derived_regions(
            &canonical,
            site_indices.as_deref(),
            self.coverage.as_deref(),
            self.data.keys(),
        )?;
        self.derived_regions = canonical;
        Ok(self)
    }

    /// Iterate over the projector keys in canonical patch order.
    ///
    /// The order is the one [`Self::iter`] documents: it depends only on the
    /// stored patches, never on insertion order or hash-map state.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(3);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0, 3.0])?],
    ///     vec![0usize],
    /// )?;
    /// let patches = (0..3)
    ///     .map(|value| SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), value)])?))
    ///     .collect::<Result<Vec<_>, _>>()?;
    /// let partition = PartitionedTreeTN::from_subdomains(patches)?;
    /// let values: Vec<usize> = partition
    ///     .projectors()
    ///     .map(|projector| projector.get(&site).ok_or("missing site"))
    ///     .collect::<Result<_, _>>()?;
    /// assert_eq!(values, vec![0, 1, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn projectors(&self) -> impl Iterator<Item = &Projector> {
        self.ordered_entries()
            .into_iter()
            .map(|(projector, _)| projector)
    }

    /// Iterate over immutable `(projector, patch)` pairs in canonical patch order.
    ///
    /// Inspects only stored patches; see [`Self::derived_regions`] for unstored
    /// derived subdomains.
    ///
    /// Patches are ordered by their site layout (node name, axis, tags,
    /// dimension and prime level of every site leg), then by their projector
    /// coordinates at those positions; patches that tie on both are ordered by
    /// payload content. Index allocation ids and hash-map state never enter the
    /// order, so two partitions holding the same patches iterate identically
    /// whatever order they were built in, and so do repeated runs of the same
    /// program. Order-dependent downstream steps, such as a truncated pairwise
    /// sum, are therefore reproducible. The one exception is a tie on layout and
    /// coordinates between payloads whose content cannot be read without
    /// materializing them, which have no content digest; such patches keep
    /// their stored order. Collecting the order costs one sort of
    /// the patch list per call.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(4);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let patch = |value: usize| {
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), value)])?)
    /// };
    /// let forward = PartitionedTreeTN::from_subdomains((0..4).map(patch).collect::<Result<Vec<_>, _>>()?)?;
    /// let backward =
    ///     PartitionedTreeTN::from_subdomains((0..4).rev().map(patch).collect::<Result<Vec<_>, _>>()?)?;
    /// let keys = |partition: &PartitionedTreeTN| -> Vec<Projector> {
    ///     partition.iter().map(|(projector, _)| projector.clone()).collect()
    /// };
    /// assert_eq!(keys(&forward), keys(&backward));
    /// assert_eq!(keys(&forward)[0], Projector::from_pairs([(site, 0)])?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = (&Projector, &SubDomainTreeTN<V>)> {
        self.ordered_entries().into_iter()
    }

    /// Iterate over immutable patches in canonical patch order.
    ///
    /// The order is the one [`Self::iter`] documents.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 1)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 0)])?)?,
    /// ])?;
    /// let first = partition.values().next().ok_or("empty partition")?;
    /// assert_eq!(first.projector().get(&site), Some(0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn values(&self) -> impl Iterator<Item = &SubDomainTreeTN<V>> {
        self.ordered_patches().into_iter()
    }

    /// Stored `(projector, patch)` pairs in canonical patch order.
    fn ordered_entries(&self) -> Vec<(&Projector, &SubDomainTreeTN<V>)> {
        let mut entries: Vec<_> = self.data.iter().collect();
        sort_entries::<_, _, V>(&mut entries);
        entries
    }

    /// Construct a partition from validated patches.
    ///
    /// Equal projector keys replace earlier patches in input order. Different
    /// compatible projectors are rejected; all topology, site-space, dtype,
    /// projector, and overlap checks finish before the returned map is built.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] for different
    /// overlapping keys, [`PartitionedTreeTNError::TopologyMismatch`] or
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] for inconsistent patch
    /// structure, [`PartitionedTreeTNError::DTypeMismatch`] for mixed scalar
    /// dtypes, or the construction/validation source errors from a patch.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let make = |value| -> Result<_, Box<dyn std::error::Error>> {
    ///     let data = TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], vec![value, value])?],
    ///         vec![0usize],
    ///     )?;
    ///     Ok(SubDomainTreeTN::new(
    ///         data,
    ///         Projector::from_pairs([(site.clone(), value as usize)])?,
    ///     )?)
    /// };
    /// let partition = PartitionedTreeTN::from_subdomains(vec![make(0.0)?, make(1.0)?])?;
    /// assert_eq!(partition.len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_subdomains(subdomains: Vec<SubDomainTreeTN<V>>) -> Result<Self> {
        let references: Vec<_> = subdomains.iter().collect();
        validate_candidate_set(&references)?;

        let mut data = FxHashMap::with_capacity_and_hasher(subdomains.len(), Default::default());
        for subdomain in subdomains {
            let projector = subdomain.projector().clone();
            data.remove(&projector);
            data.insert(projector, subdomain);
        }
        let mut partition = Self {
            data,
            coverage: None,
            derived_regions: Vec::new(),
            site_indices: None,
        };
        partition.site_indices = partition
            .ordered_entries()
            .first()
            .map(|(_, p)| extract_ordered_site_indices(p));
        Ok(partition)
    }

    /// Construct a partition from patches whose projectors are certified
    /// pairwise disjoint by the caller, such as the leaves of one split tree
    /// or the output of a projector-preserving map.
    ///
    /// # Caller contract
    ///
    /// The caller certifies that all projectors in `subdomains` are distinct
    /// and pairwise disjoint. Unlike [`Self::from_subdomains`], this
    /// constructor skips the quadratic pairwise overlap check. Passing
    /// overlapping or duplicate projectors violates this contract and may
    /// produce an invalid partition.
    ///
    /// # What is still checked
    ///
    /// Every patch is still validated in linear time:
    /// - per-patch invariants (tensor-network data validity, projector indices
    ///   present in the site space with in-bounds coordinates, and any budget
    ///   or implicit-identity invariants),
    /// - common named topology and site-index placement across all patches,
    /// - common scalar dtype across all patches.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`],
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`], or another
    /// per-patch validation error if any patch or pair of patches violates the
    /// checked invariants above.
    pub fn from_disjoint_subdomains(subdomains: Vec<SubDomainTreeTN<V>>) -> Result<Self> {
        let references: Vec<_> = subdomains.iter().collect();
        validate_candidate_structure_and_dtype(&references)?;
        let data = subdomains
            .into_iter()
            .map(|subdomain| (subdomain.projector().clone(), subdomain))
            .collect();
        let mut partition = Self {
            data,
            coverage: None,
            derived_regions: Vec::new(),
            site_indices: None,
        };
        partition.site_indices = partition
            .ordered_entries()
            .first()
            .map(|(_, p)| extract_ordered_site_indices(p));
        Ok(partition)
    }

    /// Return a new partition with the specified existing patches replaced,
    /// without re-checking pairwise disjointness across the whole partition.
    ///
    /// Every `(key, patch)` pair in `changed` must refer to a projector key
    /// that already exists in `self`, and `patch.projector()` must equal
    /// `key`. Duplicate keys in `changed` are rejected. Each replacement patch
    /// is validated in $O(1)$ against its own invariants and against the
    /// existing patch it replaces (topology, site-index placement, and scalar
    /// dtype), so validation scales with the number of changed patches rather
    /// than quadratically with the total patch count.
    ///
    /// Because the set of projector keys is unchanged, [`Self::coverage`] is
    /// preserved. `self` is left untouched on any error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`PartitionedTreeTNError::DerivedRegion`] when `self` carries derived
    ///   regions;
    /// - [`PartitionedTreeTNError::LayoutMismatch`] when a key in `changed`
    ///   does not exist in `self`;
    /// - [`PartitionedTreeTNError::OverlappingProjectors`] when `changed`
    ///   contains duplicate keys;
    /// - [`PartitionedTreeTNError::ProjectorMismatch`] when a replacement
    ///   patch's projector does not equal its key;
    /// - [`PartitionedTreeTNError::TopologyMismatch`],
    ///   [`PartitionedTreeTNError::SiteIndexMismatch`],
    ///   [`PartitionedTreeTNError::DTypeMismatch`], or a per-patch validation
    ///   error when a replacement patch is incompatible with the partition.
    pub fn replace_selected(
        &self,
        changed: impl IntoIterator<Item = (Projector, SubDomainTreeTN<V>)>,
    ) -> Result<Self> {
        ensure_no_derived_regions(self.derived_regions())?;
        let mut seen = FxHashSet::default();
        let mut updates = Vec::new();
        for (key, patch) in changed {
            let Some(existing) = self.data.get(&key) else {
                return Err(PartitionedTreeTNError::LayoutMismatch { projector: key });
            };
            if !seen.insert(key.clone()) {
                return Err(PartitionedTreeTNError::OverlappingProjectors);
            }
            if patch.projector() != &key {
                return Err(PartitionedTreeTNError::ProjectorMismatch);
            }
            patch.validate_invariants()?;
            if !existing.has_implicit_identity_nodes() && !patch.has_implicit_identity_nodes() {
                ensure_same_tree_structure(existing.data(), patch.data())?;
            } else {
                crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                    existing, &patch,
                )?;
            }
            ensure_same_dtype(existing.scalar_kind()?, patch.scalar_kind()?)?;
            updates.push((key, patch));
        }

        let mut data = self.data.clone();
        for (key, patch) in updates {
            data.insert(key, patch);
        }
        let mut result = Self {
            data,
            coverage: self.coverage.clone(),
            derived_regions: Vec::new(),
            site_indices: self.site_indices.clone(),
        };
        if let Some((_, patch)) = result.ordered_entries().first() {
            result.site_indices = Some(extract_ordered_site_indices(patch));
        }
        Ok(result)
    }

    /// Construct a partition containing one patch.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorIndexNotFound`] or
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for an invalid
    /// stored projector, [`PartitionedTreeTNError::InvalidTopology`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], or
    /// [`PartitionedTreeTNError::UnsupportedDType`] for invalid TreeTN data, and
    /// typed [`PartitionedTreeTNError::TreeTN`],
    /// [`PartitionedTreeTNError::TensorStorage`], or
    /// [`PartitionedTreeTNError::TensorConstruction`] source failures.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let data = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![2.0_f64, 0.0])?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(data)?)?;
    /// assert_eq!(partition.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_subdomain(subdomain: SubDomainTreeTN<V>) -> Result<Self> {
        Self::from_subdomains(vec![subdomain])
    }

    /// Insert or exactly replace one patch transactionally.
    ///
    /// An equal projector key replaces both the old key and value. A different
    /// compatible key is rejected. No mutation occurs until the candidate has
    /// passed all partition invariant checks. For an empty partition with
    /// recorded site indices, the new patch must match their order and dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when the patch overlaps an existing derived target.
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], or a typed patch validation
    /// error. On error, the partition is unchanged.
    pub fn insert(&mut self, subdomain: SubDomainTreeTN<V>) -> Result<()> {
        self.validate_contents()?;
        subdomain.validate_invariants()?;
        if let Some(template) = self.data.values().next() {
            if template.has_implicit_identity_nodes() || subdomain.has_implicit_identity_nodes() {
                crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                    template, &subdomain,
                )?;
            } else {
                ensure_same_tree_structure(template.data(), subdomain.data())?;
            }
            ensure_same_dtype(template.scalar_kind()?, subdomain.scalar_kind()?)?;
        } else {
            if let Some(recorded) = &self.site_indices {
                ensure_site_indices_match(recorded, &extract_ordered_site_indices(&subdomain))?;
            }
            if !self.derived_regions.is_empty() {
                let (sites, _) = subdomain
                    .data()
                    .all_site_indices()
                    .map_err(PartitionedTreeTNError::from)?;
                validate_derived_regions(
                    &self.derived_regions,
                    Some(&sites),
                    self.coverage.as_deref(),
                    std::iter::once(subdomain.projector()),
                )?;
            }
        }
        if self
            .derived_regions
            .iter()
            .any(|region| subdomain.projector().intersection(&region.target).is_some())
        {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
        self.insert_prevalidated(subdomain)
    }

    /// Insert a subdomain that has already satisfied every partition invariant.
    ///
    /// This private incremental path skips re-validating all existing patches
    /// and the candidate itself, which internal algebra already produces from
    /// validated operands, and checks only projector-key overlap. Repeatedly
    /// calling the public [`Self::insert`] while building a result is cubic in
    /// the patch count because each call rescans the full partition.
    fn insert_prevalidated(&mut self, subdomain: SubDomainTreeTN<V>) -> Result<()> {
        let projector = subdomain.projector().clone();
        for existing in self.data.keys() {
            if existing != &projector && existing.is_compatible_with(&projector) {
                return Err(PartitionedTreeTNError::OverlappingProjectors);
            }
        }
        self.data.remove(&projector);
        self.data.insert(projector, subdomain);
        self.site_indices = self
            .ordered_entries()
            .first()
            .map(|(_, p)| extract_ordered_site_indices(p))
            .or_else(|| self.site_indices.take());
        Ok(())
    }

    /// Append another partition transactionally.
    ///
    /// Equal keys replace existing patches. Different overlapping keys are
    /// rejected, including overlaps between the two inputs. Every candidate is
    /// validated before this partition is mutated. If either input is empty,
    /// any recorded site layouts must agree in order and dimensions. An empty
    /// partition without a layout places no constraint on the other layout.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] for an invalid
    /// layout, [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`] when an incoming patch overlaps an existing derived target,
    /// [`PartitionedTreeTNError::DerivedRegion`] when `other` carries derived regions,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] for incompatible patch
    /// metadata. On error, `self` is unchanged.
    pub fn append(&mut self, other: Self) -> Result<()> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(other.derived_regions())?;

        if let (Some(left), Some(right)) = (self.data.values().next(), other.data.values().next()) {
            if left.has_implicit_identity_nodes() || right.has_implicit_identity_nodes() {
                crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                    left, right,
                )?;
            } else {
                ensure_same_tree_structure(left.data(), right.data())?;
            }
            ensure_same_dtype(left.scalar_kind()?, right.scalar_kind()?)?;
        } else {
            if let (Some(left_sites), Some(right_sites)) = (&self.site_indices, &other.site_indices)
            {
                ensure_site_indices_match(left_sites, right_sites)?;
            }
            if self.data.is_empty()
                && !self.derived_regions.is_empty()
                && let Some(right) = other.data.values().next()
            {
                let (sites, _) = right
                    .data()
                    .all_site_indices()
                    .map_err(PartitionedTreeTNError::from)?;
                validate_derived_regions(
                    &self.derived_regions,
                    Some(&sites),
                    self.coverage.as_deref(),
                    other.data.keys(),
                )?;
            }
        }

        for projector in other.data.keys() {
            if self
                .derived_regions
                .iter()
                .any(|region| projector.intersection(&region.target).is_some())
            {
                return Err(PartitionedTreeTNError::OverlappingProjectors);
            }
        }

        ensure_union_disjoint(&self.data, &other.data)?;

        let other_site_indices = other.site_indices;
        for (projector, subdomain) in other.data {
            self.data.remove(&projector);
            self.data.insert(projector, subdomain);
        }
        self.site_indices = self
            .ordered_entries()
            .first()
            .map(|(_, p)| extract_ordered_site_indices(p))
            .or_else(|| self.site_indices.take())
            .or(other_site_indices);
        Ok(())
    }

    /// Append a vector of patches using the same transactional checks as
    /// [`Self::append`].
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when an incoming patch overlaps an existing derived target.
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] for incompatible patches, plus
    /// the typed projector, topology, dtype, tensor, and TreeTN validation errors
    /// documented by [`Self::from_subdomain`]. `self` is unchanged on failure.
    pub fn append_subdomains(&mut self, subdomains: Vec<SubDomainTreeTN<V>>) -> Result<()> {
        let other = Self::from_subdomains(subdomains)?;
        self.append(other)
    }

    /// Compute the squared Frobenius norm of all eager patches.
    ///
    /// This sums each stored patch's squared norm in canonical patch order, so
    /// the result does not depend on insertion or hash order, without
    /// remasking or dense materialization. The receiver is borrowed immutably;
    /// each patch's norm implementation clones its TreeTN wrapper for
    /// canonicalization. The square of a norm above about `1.3e154` overflows;
    /// use [`Self::norm`] for the norm itself.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::OutsideCoverage`] when the partition
    /// has a partial coverage that does not cover the whole domain,
    /// [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions,
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] when stored partition metadata
    /// is inconsistent, the validation errors documented by
    /// [`Self::from_subdomain`], or [`PartitionedTreeTNError::TreeTN`] when a
    /// patch norm cannot be evaluated.
    pub fn norm_squared(&self) -> Result<f64> {
        self.validate_contents()?;
        ensure_covered(&Projector::new(), self.coverage())?;
        ensure_no_derived_regions(self.derived_regions())?;
        self.ordered_patches()
            .into_iter()
            .try_fold(0.0, |sum, subdomain| Ok(sum + subdomain.norm_squared()?))
    }

    /// Compute the Frobenius norm of all eager patches.
    ///
    /// This combines patch norms with scaled `hypot` accumulation, preserving
    /// representable norms even when their squares overflow or underflow.
    /// Patches use canonical contribution order. The receiver is borrowed
    /// immutably and no full dense tensor is materialized.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns the concrete validation variants documented by
    /// [`Self::norm_squared`], including
    /// [`PartitionedTreeTNError::OutsideCoverage`],
    /// [`PartitionedTreeTNError::DerivedRegion`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], and
    /// [`PartitionedTreeTNError::TreeTN`].
    pub fn norm(&self) -> Result<f64> {
        self.validate_contents()?;
        ensure_covered(&Projector::new(), self.coverage())?;
        ensure_no_derived_regions(self.derived_regions())?;
        self.ordered_patches()
            .into_iter()
            .try_fold(0.0_f64, |norm, patch| Ok(norm.hypot(patch.norm()?)))
    }

    /// Stored patches in canonical patch order, independent of insertion and
    /// hash order.
    pub(crate) fn ordered_patches(&self) -> Vec<&SubDomainTreeTN<V>> {
        let mut patches: Vec<_> = self.data.values().collect();
        sort_by_patch_order(
            &mut patches,
            |a, b| a.patch_order_key().cmp(b.patch_order_key()),
            |patch| patch.content_digest(),
        );
        patches
    }

    /// Refine every patch onto the layout projectors it is compatible with.
    ///
    /// Each patch is replaced by its exact projections onto the compatible layout
    /// projectors, merged with the restrictions the patch already carries, so a
    /// patch region is covered by the sub-patches of the layout projectors inside
    /// it and no value is truncated. This lets a caller combine partitions with
    /// different patch layouts without projecting patches by hand. Unlike the
    /// automatic refinement in [`Self::add`] and [`Self::contract`], this method
    /// is not limited by [`AUTOMATIC_REFINEMENT_LIMIT`]: the result can hold up
    /// to the patch count times `layout.len()` patches.
    ///
    /// # Arguments
    ///
    /// * `layout` - Pairwise-disjoint projectors to refine onto, normally a common
    ///   refinement of the operands' layouts as returned by
    ///   [`Self::common_refinement`]. Coordinates are zero-based.
    ///
    /// # Returns
    ///
    /// A new partition whose keys are the layout projectors merged with the
    /// restrictions of the patch they were projected from. A layout projector that
    /// conflicts with every patch contributes nothing, a patch region that no
    /// layout projector covers is dropped, and an empty `layout` returns an empty
    /// partition. When `self` carries a coverage, the result carries that coverage
    /// intersected with `layout` (dropping any disjoint derived-region records so
    /// later reads outside `layout` report [`PartitionedTreeTNError::OutsideCoverage`]);
    /// when `self.coverage()` is `None`, disjoint derived-region records are carried
    /// unchanged so they do not silently read as zero.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when `layout` is
    /// not pairwise disjoint (duplicate projectors included),
    /// [`PartitionedTreeTNError::DerivedRegion`] when any layout projector overlaps a derived region,
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`] when a layout projector
    /// fixes an index this partition's tree does not carry,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when a layout index matches a
    /// site identity with a different dimension,
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for a coordinate
    /// beyond that index's dimension, and the patch, topology, dtype, and TreeTN
    /// validation errors documented by [`Self::from_subdomain`]. The receiver is
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// // One patch over (k1, k2), refined on k2 into its two sub-patches.
    /// let k1 = DynIndex::new_dyn(2);
    /// let k2 = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![k1.clone(), k2.clone()],
    ///         vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let coarse = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(k1.clone(), 0)])?,
    /// )?)?;
    /// let layout = vec![
    ///     Projector::from_pairs([(k1.clone(), 0), (k2.clone(), 0)])?,
    ///     Projector::from_pairs([(k1.clone(), 0), (k2, 1)])?,
    /// ];
    /// let refined = coarse.refine_to(&layout)?;
    /// assert_eq!(refined.len(), 2);
    /// assert!(refined.contains(&layout[1]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn refine_to(&self, layout: &[Projector]) -> Result<Self> {
        self.validate_contents()?;
        if !Projector::are_disjoint(layout) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
        for projector in layout {
            ensure_disjoint_from_derived(projector, self.derived_regions())?;
        }
        let mut patches = Vec::new();
        for patch in self.ordered_patches() {
            for projector in layout {
                let Some(projected) = patch.project(projector)? else {
                    continue;
                };
                patches.push(projected);
            }
        }
        let result = Self::from_disjoint_subdomains(patches)?;
        let result = result.with_canonical_coverage(refine_coverage(self.coverage(), layout));
        if self.coverage().is_none() && !self.derived_regions().is_empty() {
            Ok(result.with_canonical_derived_regions(self.derived_regions().to_vec()))
        } else {
            Ok(result)
        }
    }

    /// Return the common refinement of the operands' patch layouts.
    ///
    /// The result is a pairwise-disjoint projector list such that every patch
    /// projector of every operand is exactly a union of atoms, including the part
    /// of one operand's region that the other operands do not cover. Refining each
    /// operand onto these atoms with [`Self::refine_to`] gives operand layouts
    /// that [`Self::add`] can sum patch by patch. The atom count is not limited
    /// by [`AUTOMATIC_REFINEMENT_LIMIT`], so this is the way to combine operands
    /// whose common refinement exceeds it.
    ///
    /// # Arguments
    ///
    /// * `operands` - Partitions whose layouts are refined. They need not share a
    ///   site space; only their projector entries are combined.
    ///
    /// # Returns
    ///
    /// Atoms in canonical projector order, so the result depends neither on the
    /// operand order nor on hash-map iteration order.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when one
    /// operand's own stored layout is not pairwise disjoint,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when two operands' projectors
    /// fix the same index identity to coordinates of different dimensions, plus
    /// the patch, dtype, and topology validation errors documented by
    /// [`Self::from_subdomain`]. Only projector entries are combined, so an index
    /// that just one operand projects is not compared with the other operands'
    /// site spaces; [`Self::refine_to`] rejects a layout index that conflicts with
    /// a receiving tree.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let k1 = DynIndex::new_dyn(2);
    /// let k2 = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![k1.clone(), k2.clone()],
    ///         vec![1.0_f64; 4],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let patch = |pairs: Vec<(DynIndex, usize)>|
    ///     -> Result<_, Box<dyn std::error::Error>> {
    ///     Ok(SubDomainTreeTN::new(tree.clone(), Projector::from_pairs(pairs)?)?)
    /// };
    /// let coarse = PartitionedTreeTN::from_subdomains(vec![
    ///     patch(vec![(k1.clone(), 0)])?,
    ///     patch(vec![(k1.clone(), 1)])?,
    /// ])?;
    /// let fine = PartitionedTreeTN::from_subdomains(vec![
    ///     patch(vec![(k1.clone(), 0), (k2.clone(), 0)])?,
    ///     patch(vec![(k1.clone(), 0), (k2.clone(), 1)])?,
    ///     patch(vec![(k1.clone(), 1)])?,
    /// ])?;
    /// let atoms = PartitionedTreeTN::common_refinement(&[&coarse, &fine])?;
    /// // The fine layout already is the common refinement.
    /// assert_eq!(atoms.len(), 3);
    /// assert_eq!(fine.refine_to(&atoms)?.len(), 3);
    /// assert_eq!(coarse.refine_to(&atoms)?.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn common_refinement(operands: &[&Self]) -> Result<Vec<Projector>> {
        for operand in operands {
            operand.validate_contents()?;
        }
        let patches: Vec<Projector> = operands
            .iter()
            .flat_map(|operand| operand.data.keys().cloned())
            .collect();
        common_refinement_of_projectors(&patches, None)
    }

    /// Add two partitions patch-wise, exactly.
    ///
    /// Identical projector keys are added with strict [`TreeTN::add`] semantics,
    /// so the bonds of a key present in both operands add and nothing is
    /// truncated. A key present on only one side is copied as the other side's
    /// zero contribution. To truncate the summed keys in the same call, use
    /// [`Self::add_truncated`].
    ///
    /// When either operand carries a [`Self::coverage`], the result carries the
    /// intersection of the operands' coverages (`None` acts as the whole domain),
    /// and any patch extending outside that intersection is projected onto the
    /// covered region (patches completely outside it are dropped).
    ///
    /// Every sum here has exactly two terms, one per operand, so this method
    /// takes no [`SumEngine`]: for two terms the binary add and the N-ary
    /// direct sum do the same work. To sum many partitions at once, use
    /// [`Self::sum`].
    ///
    /// # Different patch layouts
    ///
    /// The operands may have different patch layouts. When a key of one side
    /// overlaps a different key of the other, both operands are first refined
    /// onto [`Self::common_refinement`], which keeps the part of every patch
    /// that the other operand does not cover, so the sum is exact rather than
    /// clipped to the overlap. The refinement masks sites and truncates nothing;
    /// it can increase the patch count. When the layouts are already
    /// equal or disjoint, no refinement runs and the result is unchanged. A
    /// common refinement with more than [`AUTOMATIC_REFINEMENT_LIMIT`] atoms is
    /// rejected before either operand is refined.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a
    /// projector pair mixes implicit-identity and full patches or an explicit
    /// tensor is non-admitted.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for an empty operand,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] before patch shortcuts,
    /// [`PartitionedTreeTNError::OverlappingProjectors`] for an operand whose
    /// own stored layout is invalid,
    /// [`PartitionedTreeTNError::RefinementTooLarge`] when the common refinement
    /// has more than [`AUTOMATIC_REFINEMENT_LIMIT`] atoms, or a typed TreeTN
    /// error for addition.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let patch = |values: Vec<f64>, coordinate: usize|
    ///     -> Result<_, Box<dyn std::error::Error>> {
    ///     let tree = TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
    ///         vec![0usize],
    ///     )?;
    ///     Ok(SubDomainTreeTN::new(
    ///         tree,
    ///         Projector::from_pairs([(site.clone(), coordinate)])?,
    ///     )?)
    /// };
    /// let left = PartitionedTreeTN::from_subdomains(vec![
    ///     patch(vec![1.0, 0.0], 0)?,
    ///     patch(vec![0.0, 2.0], 1)?,
    /// ])?;
    /// let right = PartitionedTreeTN::from_subdomain(patch(vec![10.0, 0.0], 0)?)?;
    ///
    /// let sum = left.add(&right)?;
    /// assert_eq!(sum.len(), 2);
    /// assert_eq!(sum.to_treetn()?.to_dense()?.to_vec::<f64>()?, vec![11.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.add_with(other, None, AUTOMATIC_REFINEMENT_LIMIT)
    }

    /// Add two partitions patch-wise and truncate every key present in both.
    ///
    /// Each key present in both operands is added exactly, as in [`Self::add`],
    /// and the sum is then truncated towards `center` with `options`. A key
    /// present on only one side is copied without truncation. Coverage is
    /// intersected and patches are restricted to the intersected coverage as in
    /// [`Self::add`].
    ///
    /// The resulting error is not bounded by the cutoff in `options`: that
    /// threshold bounds the discarded weight of one local factorization, and
    /// each key's sum is truncated on its own, over several bonds. Use
    /// `max_bond_dim` when a hard retained-rank bound is required.
    ///
    /// Operands with different patch layouts are first refined onto
    /// [`Self::common_refinement`], as described for [`Self::add`]; the keys
    /// present in both refined operands are then the ones truncated.
    ///
    /// # Arguments
    ///
    /// * `center` - Node of the shared topology that each truncated key's
    ///   TreeTN is canonicalized towards.
    /// * `options` - Truncation applied to each key present in both operands.
    ///   `TruncationOptions::default()` uses the TreeTN default policy;
    ///   `max_bond_dim` caps every truncated key's bonds.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a
    /// projector pair mixes implicit-identity and full patches or an explicit
    /// tensor is non-admitted.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] for an invalid
    /// truncation option before any other check, the errors documented by
    /// [`Self::add`], [`PartitionedTreeTNError::InvalidCenter`] for a center
    /// absent from either operand's topology, or a typed TreeTN error for
    /// truncation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// // A two-node chain whose bond has dimension 2.
    /// let k = DynIndex::new_dyn(2);
    /// let a = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0, 5.0])?,
    ///         IdxTensor::from_dense(vec![bond, a], vec![1.0_f64, 0.0, 0.0, 1.0])?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let key = Projector::from_pairs([(k, 0)])?;
    /// let partition =
    ///     PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(tree, key.clone())?)?;
    ///
    /// // The exact sum's bond is 2 + 2; the truncated sum's is capped at 1.
    /// let exact = partition.add(&partition)?;
    /// let truncated = partition.add_truncated(
    ///     &partition,
    ///     &0,
    ///     TruncationOptions::default().with_max_bond_dim(1),
    /// )?;
    /// assert_eq!(exact.get(&key).ok_or("missing key")?.data().link_dims(), vec![4]);
    /// assert_eq!(truncated.get(&key).ok_or("missing key")?.data().link_dims(), vec![1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn add_truncated(
        &self,
        other: &Self,
        center: &V,
        options: TruncationOptions,
    ) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.add_with(other, Some((center, options)), AUTOMATIC_REFINEMENT_LIMIT)
    }

    /// Scale every patch in the partition by `scalar`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns the validation errors of [`Self::norm_squared`] when the
    /// partition is inconsistent, or [`PartitionedTreeTNError::TreeTN`] when
    /// scaling a patch fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site, 0)])?,
    /// )?)?;
    /// let scaled = p.scale(AnyScalar::new_real(2.0))?;
    /// assert!((scaled.norm()? - 6.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn scale(&self, scalar: AnyScalar) -> Result<Self> {
        self.validate_contents()?;
        let mut data = FxHashMap::with_capacity_and_hasher(self.data.len(), Default::default());
        for (projector, patch) in &self.data {
            let scaled_patch = if patch.has_implicit_identity_nodes() {
                crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                    patch,
                    scalar.clone(),
                    None,
                    "scale",
                )?
            } else {
                let scaled = patch
                    .data()
                    .scale(scalar.clone())
                    .map_err(PartitionedTreeTNError::from)?;
                SubDomainTreeTN::new(scaled, projector.clone())?
            };
            data.insert(projector.clone(), scaled_patch);
        }
        Ok(Self {
            data,
            coverage: self.coverage.clone(),
            derived_regions: self.derived_regions.clone(),
            site_indices: self.site_indices.clone(),
        })
    }

    /// Compute the exact inner product `⟨self, other⟩ = Σ conj(self)_i * other_i`.
    ///
    /// Patches with equal projectors pair; a patch absent on one side is zero.
    /// When the two operands have different patch layouts, both are refined onto
    /// their common refinement (bounded by [`AUTOMATIC_REFINEMENT_LIMIT`]) before
    /// pairing.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] if either operand is empty,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::RefinementTooLarge`], or
    /// [`PartitionedTreeTNError::TreeTN`] when a patch inner product fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site, 0)])?,
    /// )?)?;
    /// assert!((p.inner(&p)?.real() - 9.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn inner(&self, other: &Self) -> Result<AnyScalar> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        self.ensure_no_implicit_identity("inner")?;
        other.ensure_no_implicit_identity("inner")?;
        let (left_template, right_template) = nonempty_templates(self, other)?;
        ensure_same_tree_structure(left_template.data(), right_template.data())?;
        ensure_same_dtype(left_template.scalar_kind()?, right_template.scalar_kind()?)?;

        if ensure_union_disjoint(&self.data, &other.data).is_ok() {
            return self.inner_patchwise(other);
        }
        let atoms = Self::common_refinement(&[self, other])?;
        ensure_refinement_within(atoms.len(), AUTOMATIC_REFINEMENT_LIMIT)?;
        let left = self.refine_to(&atoms)?;
        let right = other.refine_to(&atoms)?;
        left.inner_patchwise(&right)
    }

    fn inner_patchwise(&self, other: &Self) -> Result<AnyScalar> {
        let mut total: Option<AnyScalar> = None;
        for left in self.ordered_patches() {
            if let Some(right) = other.data.get(left.projector()) {
                let term = left.inner(right)?;
                total = Some(match total {
                    Some(acc) => acc + term,
                    None => term,
                });
            }
        }
        Ok(total.unwrap_or_else(|| {
            if TensorVectorSpace::is_complex(self) {
                AnyScalar::new_complex(0.0, 0.0)
            } else {
                AnyScalar::new_real(0.0)
            }
        }))
    }

    /// Compute the truncated linear combination `a * self + b * other` on the
    /// common refinement of both partitions, truncating each output patch once
    /// at `center`.
    ///
    /// Patches with equal projectors are combined via [`TreeTN::axpby`]; a patch
    /// absent on one side is treated as zero and scaled by the other side's
    /// coefficient. When the operands have differing layouts, both are refined
    /// onto their common refinement up to [`AUTOMATIC_REFINEMENT_LIMIT`] atoms.
    /// When either operand carries a [`Self::coverage`], the result carries the
    /// intersection of the operands' coverages (`None` acts as the whole domain),
    /// as [`Self::add`] does.
    ///
    /// # Default truncation policy
    ///
    /// Pass [`TruncationOptions::default()`] for the default policy: no maximum
    /// bond dimension cap and the default SVD truncation policy of
    /// `tensor4all-treetn`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a
    /// projector pair mixes implicit-identity and full patches or an explicit
    /// tensor is non-admitted.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for an empty operand,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::InvalidCenter`],
    /// [`PartitionedTreeTNError::InvalidOptions`],
    /// [`PartitionedTreeTNError::RefinementTooLarge`], or
    /// [`PartitionedTreeTNError::TreeTN`] when patch combination or truncation
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site, 0)])?,
    /// )?)?;
    /// let comb = p.axpby_truncated(
    ///     AnyScalar::new_real(2.0),
    ///     &p,
    ///     AnyScalar::new_real(-1.0),
    ///     &0usize,
    ///     TruncationOptions::default(),
    /// )?;
    /// assert!((comb.norm()? - 3.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn axpby_truncated(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
        center: &V,
        options: TruncationOptions,
    ) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.axpby_with(
            a,
            other,
            b,
            Some((center, options)),
            AUTOMATIC_REFINEMENT_LIMIT,
        )
    }

    fn axpby_with(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
        truncation: Option<(&V, TruncationOptions)>,
        limit: usize,
    ) -> Result<Self> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        let (left_template, right_template) = nonempty_templates(self, other)?;
        let left_imp = self.has_implicit_identity_patches();
        let right_imp = other.has_implicit_identity_patches();
        if !left_imp && !right_imp {
            ensure_same_tree_structure(left_template.data(), right_template.data())?;
        } else {
            ensure_same_topology(left_template.data(), right_template.data())?;
        }
        ensure_same_dtype(left_template.scalar_kind()?, right_template.scalar_kind()?)?;
        if let Some((center, _)) = truncation {
            ensure_center(left_template.data(), center)?;
            ensure_center(right_template.data(), center)?;
        }

        if ensure_union_disjoint(&self.data, &other.data).is_ok() {
            return self.axpby_patchwise(a, other, b, truncation);
        }
        let atoms = Self::common_refinement(&[self, other])?;
        ensure_refinement_within(atoms.len(), limit)?;
        let left = self.refine_to(&atoms)?;
        let right = other.refine_to(&atoms)?;
        let mut combined = left.axpby_patchwise(a, &right, b, truncation)?;
        // `refine_to` narrows each coverage to the atoms, which would drop
        // known-zero cells that lie in no patch; keep the documented
        // intersection of the operands' coverages instead.
        combined.coverage = intersect_coverages(self.coverage(), other.coverage());
        Ok(combined)
    }

    fn axpby_patchwise(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
        truncation: Option<(&V, TruncationOptions)>,
    ) -> Result<Self> {
        ensure_union_disjoint(&self.data, &other.data)?;

        let result_coverage = intersect_coverages(self.coverage(), other.coverage());
        if let Some(ref cov) = result_coverage {
            let needs_clip = self
                .data
                .keys()
                .chain(other.data.keys())
                .any(|projector| !projector_covered_by(projector, cov));
            if needs_clip {
                let cells = disjoint_cover(cov);
                let left = self.refine_to(&cells)?;
                let right = other.refine_to(&cells)?;
                let mut combined = left.axpby_patchwise(a, &right, b, truncation)?;
                combined.coverage = result_coverage;
                return Ok(combined);
            }
        }

        let mut data = FxHashMap::with_capacity_and_hasher(
            self.data.len() + other.data.len(),
            Default::default(),
        );
        let op_name = if truncation.is_some() {
            "axpby_truncated"
        } else {
            "axpby"
        };
        let mut projectors: Vec<Projector> =
            self.data.keys().chain(other.data.keys()).cloned().collect();
        projectors.sort_by(Projector::canonical_cmp);
        projectors.dedup();
        for projector in projectors {
            let mut combined = match (self.data.get(&projector), other.data.get(&projector)) {
                (Some(left), Some(right)) => {
                    if left.has_implicit_identity_nodes() != right.has_implicit_identity_nodes() {
                        return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                            operation: op_name,
                            reason: "cannot combine an implicit-identity patch with a full patch",
                        });
                    }
                    if left.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                            left, right,
                        )?;
                        crate::subdomain_tree_tn::implicit_identity::axpby_implicit_identity_patches(
                            left,
                            right,
                            Some((a.clone(), b.clone())),
                            None,
                            op_name,
                        )?
                    } else {
                        ensure_same_tree_structure(left.data(), right.data())?;
                        let tree = TreeTN::axpby(left.data(), a.clone(), right.data(), b.clone())
                            .map_err(PartitionedTreeTNError::from)?;
                        SubDomainTreeTN::new(tree, projector.clone())?
                    }
                }
                (Some(left), None) => {
                    if left.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                            left,
                            a.clone(),
                            None,
                            op_name,
                        )?
                    } else {
                        let tree = left
                            .data()
                            .scale(a.clone())
                            .map_err(PartitionedTreeTNError::from)?;
                        SubDomainTreeTN::new(tree, projector.clone())?
                    }
                }
                (None, Some(right)) => {
                    if right.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::scale_implicit_identity_patch(
                            right,
                            b.clone(),
                            None,
                            op_name,
                        )?
                    } else {
                        let tree = right
                            .data()
                            .scale(b.clone())
                            .map_err(PartitionedTreeTNError::from)?;
                        SubDomainTreeTN::new(tree, projector.clone())?
                    }
                }
                (None, None) => continue,
            };
            if let Some((center, options)) = truncation {
                combined.truncate(center, options)?;
            }
            data.insert(projector, combined);
        }
        Ok(Self {
            data,
            coverage: result_coverage,
            derived_regions: Vec::new(),
            site_indices: self.site_indices.clone(),
        })
    }

    /// Shared body of [`Self::add`] and [`Self::add_truncated`]: validate the
    /// operands, refine differing layouts onto at most `limit` atoms, and sum
    /// patch-wise, truncating the keys present in both operands when
    /// `truncation` is given.
    fn add_with(
        &self,
        other: &Self,
        truncation: Option<(&V, TruncationOptions)>,
        limit: usize,
    ) -> Result<Self> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        let (left_template, right_template) = nonempty_templates(self, other)?;
        let left_imp = self.has_implicit_identity_patches();
        let right_imp = other.has_implicit_identity_patches();
        if !left_imp && !right_imp {
            ensure_same_tree_structure(left_template.data(), right_template.data())?;
        } else {
            ensure_same_topology(left_template.data(), right_template.data())?;
        }
        ensure_same_dtype(left_template.scalar_kind()?, right_template.scalar_kind()?)?;
        if let Some((center, _)) = truncation {
            ensure_center(left_template.data(), center)?;
            ensure_center(right_template.data(), center)?;
        }

        if ensure_union_disjoint(&self.data, &other.data).is_ok() {
            return self.add_patchwise(other, truncation);
        }
        let atoms = Self::common_refinement(&[self, other])?;
        ensure_refinement_within(atoms.len(), limit)?;
        let left = self.refine_to(&atoms)?;
        let right = other.refine_to(&atoms)?;
        let mut summed = left.add_patchwise(&right, truncation)?;
        // `refine_to` narrows each coverage to the atoms, which would drop
        // known-zero cells that lie in no patch; keep the documented
        // intersection of the operands' coverages instead.
        summed.coverage = intersect_coverages(self.coverage(), other.coverage());
        Ok(summed)
    }

    fn add_patchwise(
        &self,
        other: &Self,
        truncation: Option<(&V, TruncationOptions)>,
    ) -> Result<Self> {
        // The union is disjoint up to equal keys, which are summed into one
        // patch, so the result needs no per-insert overlap scan.
        ensure_union_disjoint(&self.data, &other.data)?;

        let result_coverage = intersect_coverages(self.coverage(), other.coverage());
        if let Some(ref cov) = result_coverage {
            let needs_clip = self
                .data
                .keys()
                .chain(other.data.keys())
                .any(|projector| !projector_covered_by(projector, cov));
            if needs_clip {
                let cells = disjoint_cover(cov);
                let left = self.refine_to(&cells)?;
                let right = other.refine_to(&cells)?;
                let mut summed = left.add_patchwise(&right, truncation)?;
                summed.coverage = result_coverage;
                return Ok(summed);
            }
        }

        let mut data = FxHashMap::with_capacity_and_hasher(
            self.data.len() + other.data.len(),
            Default::default(),
        );
        let op_name = if truncation.is_some() {
            "add_truncated"
        } else {
            "add"
        };
        let mut projectors: Vec<Projector> =
            self.data.keys().chain(other.data.keys()).cloned().collect();
        projectors.sort_by(Projector::canonical_cmp);
        projectors.dedup();
        for projector in projectors {
            match (self.data.get(&projector), other.data.get(&projector)) {
                (Some(left), Some(right)) => {
                    if left.has_implicit_identity_nodes() != right.has_implicit_identity_nodes() {
                        return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                            operation: op_name,
                            reason: "cannot add an implicit-identity patch with a full patch",
                        });
                    }
                    let mut sum = if left.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::ensure_compatible_implicit_structure(
                            left, right,
                        )?;
                        crate::subdomain_tree_tn::implicit_identity::axpby_implicit_identity_patches(
                            left, right, None, None, op_name,
                        )?
                    } else {
                        ensure_same_tree_structure(left.data(), right.data())?;
                        left.add(right)?
                    };
                    if let Some((center, options)) = truncation {
                        sum.truncate(center, options)?;
                    }
                    data.insert(projector, sum);
                }
                (Some(left), None) => {
                    if left.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::ensure_explicit_tensors_admitted(
                            left, op_name,
                        )?;
                    }
                    data.insert(projector, left.clone());
                }
                (None, Some(right)) => {
                    if right.has_implicit_identity_nodes() {
                        crate::subdomain_tree_tn::implicit_identity::ensure_explicit_tensors_admitted(
                            right, op_name,
                        )?;
                    }
                    data.insert(projector, right.clone());
                }
                (None, None) => {}
            }
        }
        Ok(Self {
            data,
            coverage: result_coverage,
            derived_regions: Vec::new(),
            site_indices: self.site_indices.clone(),
        })
    }

    /// Contract two partitions at an explicit center.
    ///
    /// V1 requires the same named topology. Shared contractable site indices
    /// must remain assigned to the same named node; distinct site indices are
    /// retained as external output axes. Compatible patch pairs are contracted
    /// directly from their eager stored data. Projector entries absent from the
    /// output site space are pruned, and duplicate output keys are combined by
    /// strict subdomain addition followed by the requested bond truncation.
    /// [`PartitionedContractionOptions::group_sum_limit_bytes`] bounds the
    /// estimated size of each exact sum before truncation.
    /// To form only some output keys, use [`Self::contract_selected`], which
    /// skips the pairs of every other key.
    ///
    /// # Different patch layouts
    ///
    /// The operands may have different patch layouts. Overlapping output
    /// projectors without equal keys can arise from individually valid, internally
    /// disjoint input partitions, because regions such as `{a=0}` and `{b=0}` are
    /// distinct keys that still intersect in the full site space. When that
    /// happens, both operands are first refined onto the common refinement of
    /// their own uncontracted output projectors, so any two resulting output
    /// projectors are equal or disjoint. The refinement is exact: it masks
    /// sites and truncates nothing. When the predicted output projectors are
    /// already equal or disjoint, no refinement runs and the result is
    /// unchanged. A refinement with more than [`AUTOMATIC_REFINEMENT_LIMIT`]
    /// atoms is rejected before either operand is refined.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity contraction encounters a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for an empty operand,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] before pair iteration,
    /// [`PartitionedTreeTNError::InvalidCenter`],
    /// [`PartitionedTreeTNError::InvalidOptions`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`] for an operand whose own
    /// stored layout is invalid, [`PartitionedTreeTNError::RefinementTooLarge`]
    /// when a per-operand common refinement has more than
    /// [`AUTOMATIC_REFINEMENT_LIMIT`] atoms,
    /// [`PartitionedTreeTNError::GroupSumLimit`] when an exact group sum
    /// would exceed the configured limit,
    /// [`PartitionedTreeTNError::OutsideCoverage`] under the conservative
    /// contraction coverage rule when either operand's coverage constrains a
    /// contracted index (leaving both inputs untouched), or a typed
    /// TreeTN/backend error. When neither operand's coverage constrains a
    /// contracted index, the result carries the intersection of the operands'
    /// coverages on the output indices.
    ///
    /// Returns [`PartitionedTreeTNError::FitResidualCheckFailed`], naming the
    /// output patch, when the Fit of a pair fails the check that
    /// [`ContractionOptions::residual_check`] asks for.
    ///
    /// Method-specific initialization, RSVD, SRC, and residual-check option
    /// failures are [`PartitionedTreeTNError::TreeTN`] with a
    /// `TreeTNOperationError::InvalidConfiguration` source; the other invalid
    /// options listed above use [`PartitionedTreeTNError::InvalidOptions`].
    /// The operation returns a new partition, so failure cannot mutate either input.
    /// See [`PartitionedContractionOptions`] (`# Scalar-prefactor patches`) for
    /// the scalar-times-identity fast path and its acceptance/refusal contract.
    pub fn contract(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
    ) -> Result<Self> {
        let options = options.into();
        validate_contraction_options(&options.contraction)?;
        self.validate_contents()?;
        other.validate_contents()?;
        if let Some(ContractRefinementLayouts {
            left: left_atoms,
            right: right_atoms,
            derived_coverage,
        }) = self.contract_refinement_layouts(other, center, AUTOMATIC_REFINEMENT_LIMIT)?
        {
            let left = self.refine_to(&left_atoms)?;
            let right = other.refine_to(&right_atoms)?;
            let result = left.contract_with_selection(&right, center, options, None, None)?;
            return Ok(result.with_canonical_coverage(derived_coverage));
        }
        self.contract_with_selection(other, center, options, None, None)
    }

    /// Detect overlapping non-identical pair output projectors from metadata
    /// alone and return the bounded per-operand common-refinement layouts plus
    /// the original contraction's derived output coverage, or `None` when
    /// refining is unnecessary.
    ///
    /// Splits and patch ordering use logical `(node, side, axis)` output
    /// positions from [`output_site_positions`] so the resulting layout is
    /// independent of `DynIndex` allocation IDs.
    pub(super) fn contract_refinement_layouts(
        &self,
        other: &Self,
        center: &V,
        limit: usize,
    ) -> Result<Option<ContractRefinementLayouts>> {
        let Some((left_template, right_template, output_sites)) =
            prepare_contraction(self, other, center)?
        else {
            return Ok(None);
        };

        // Only overlapping pairs have an output; the index lists them in the
        // order of the right operand's patches, as the pairwise loop did.
        let rights: Vec<&SubDomainTreeTN<V>> = other.data.values().collect();
        let right_projectors: Vec<&Projector> =
            rights.iter().map(|right| right.projector()).collect();
        let right_index = ProjectorIndex::new(&right_projectors);
        let mut outputs: Vec<Projector> = Vec::new();
        let any_implicit =
            self.has_implicit_identity_patches() || other.has_implicit_identity_patches();
        for left in self.data.values() {
            for position in right_index.overlapping(left.projector()) {
                let Some(merged) = left.projector().intersection(right_projectors[position]) else {
                    continue;
                };
                if any_implicit {
                    let pair_out =
                        contraction_output_site_indices(left.data(), rights[position].data())?;
                    outputs.push(merged.filter_indices(&pair_out));
                } else {
                    outputs.push(merged.filter_indices(&output_sites));
                }
            }
        }
        let output_references: Vec<&Projector> = outputs.iter().collect();
        if !has_overlapping_pair(&output_references, true) {
            return Ok(None);
        }

        // Validate coverage and derived regions on the original operands before
        // `refine_to` narrows coverage or ignores derived regions outside the
        // output atoms.
        let derived_coverage =
            derive_contraction_coverage(self.coverage(), other.coverage(), &output_sites)?;
        ensure_contraction_derived_allowed(
            self.derived_regions(),
            other.derived_regions(),
            &output_sites,
            None,
        )?;

        let left_sites: Vec<DynIndex> = if any_implicit {
            self.union_node_sites().into_values().flatten().collect()
        } else {
            left_template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?
                .0
        };
        let right_sites: Vec<DynIndex> = if any_implicit {
            other.union_node_sites().into_values().flatten().collect()
        } else {
            right_template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?
                .0
        };
        let fixed = fixed_projector_indices(&outputs);
        let site_positions = output_site_positions(self, other, &fixed);
        let index_cmp =
            |left: &DynIndex, right: &DynIndex| compare_by_positions(&site_positions, left, right);
        let side_layout = |sites: &[DynIndex]| -> Result<Vec<Projector>> {
            let side_outputs: Vec<Projector> = outputs
                .iter()
                .map(|output| output.filter_indices(sites))
                .collect();
            common_refinement_of_projectors_ordered(&side_outputs, Some(limit), &index_cmp)
        };
        let left_atoms = side_layout(&left_sites)?;
        let right_atoms = side_layout(&right_sites)?;
        Ok(Some(ContractRefinementLayouts {
            left: left_atoms,
            right: right_atoms,
            derived_coverage,
        }))
    }

    /// Refine both operands if some pair output projector overlaps another
    /// without being equal, and return `None` when refining is unnecessary.
    #[cfg(test)]
    fn refined_for_contract(
        &self,
        other: &Self,
        center: &V,
        limit: usize,
    ) -> Result<Option<(Self, Self)>> {
        let Some(layouts) = self.contract_refinement_layouts(other, center, limit)? else {
            return Ok(None);
        };
        Ok(Some((
            self.refine_to(&layouts.left)?,
            other.refine_to(&layouts.right)?,
        )))
    }

    /// Contract two partitions, forming only the output patches whose
    /// projector is in `wanted`.
    ///
    /// The output projector of a patch pair is known before the pair is
    /// contracted: it is the intersection of the two projectors without the
    /// entries on contracted site indices. A pair whose output projector is not
    /// in `wanted` is skipped and never contracted, so the cost follows the
    /// number of pairs that reach a wanted output rather than all compatible
    /// pairs. Every returned patch equals the patch [`Self::contract`] returns
    /// under the same key when both operate on the same patch pairs: the same
    /// pairs are summed in the same order. Unlike [`Self::contract`], this method
    /// never refines the operands, so for different patch layouts its keys are the
    /// unrefined pair output keys. See [`PartitionedContractionOptions`]
    /// (`# Scalar-prefactor patches`) for the scalar-times-identity fast path.
    ///
    /// # Arguments
    ///
    /// * `other` - Second operand, with the same named topology.
    /// * `center` - Existing node used as the contraction and truncation center.
    /// * `options` - TreeTN contraction method, rank policy, and group-sum options.
    /// * `wanted` - Exact output projector keys to form. They are compared by
    ///   equality with the output keys, which carry only uncontracted site
    ///   indices. Duplicates are ignored. A key that no pair produces has no
    ///   output patch; an empty slice returns an empty partition.
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when a derived region constrains a contracted index or overlaps `wanted`.
    ///
    /// Returns the errors of [`Self::contract`]:
    /// [`PartitionedTreeTNError::Empty`] for an empty operand,
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] before pair iteration,
    /// [`PartitionedTreeTNError::InvalidCenter`],
    /// [`PartitionedTreeTNError::InvalidOptions`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`] for overlapping wanted
    /// output layouts, [`PartitionedTreeTNError::GroupSumLimit`] when a wanted
    /// output's group sum would exceed the configured limit,
    /// [`PartitionedTreeTNError::OutsideCoverage`] when either operand's
    /// coverage constrains a contracted index (conservative rule) or when any
    /// projector in `wanted` lies outside the operands' derived output
    /// coverage, or a typed TreeTN/backend error. When all checks succeed, the
    /// result's coverage is set to the canonicalized `wanted` projectors. Operand validation runs even when no pair is
    /// selected.
    ///
    /// Returns [`PartitionedTreeTNError::FitResidualCheckFailed`], naming the
    /// wanted output patch, when the Fit of a pair fails the check that
    /// [`ContractionOptions::residual_check`] asks for.
    ///
    /// Method-specific invalid initialization, RSVD, SRC, or residual-check
    /// options use [`PartitionedTreeTNError::TreeTN`] with an
    /// `TreeTNOperationError::InvalidConfiguration` source; other invalid
    /// options use [`PartitionedTreeTNError::InvalidOptions`]. Neither input
    /// is mutated.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// // Left is a 2x2 matrix over (x, k) split into its two rows; right is
    /// // the all-ones vector over k. Contracting k gives the row sums.
    /// let x = DynIndex::new_dyn(2);
    /// let k = DynIndex::new_dyn(2);
    /// let matrix = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(matrix.clone(), Projector::from_pairs([(x.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(matrix, Projector::from_pairs([(x.clone(), 1)])?)?,
    /// ])?;
    /// let ones = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(
    ///     TreeTN::from_tensors(vec![IdxTensor::from_dense(vec![k], vec![1.0_f64, 1.0])?], vec![0usize])?,
    /// )?)?;
    ///
    /// let row1 = Projector::from_pairs([(x, 1)])?;
    /// let selected =
    ///     rows.contract_selected(&ones, &0, ContractionOptions::default(), &[row1.clone()])?;
    /// assert_eq!(selected.len(), 1);
    /// // Row 1 of the column-major matrix [[1, 3], [2, 4]] sums to 6; the
    /// // patch is masked to x = 1, so its x = 0 entry is zero.
    /// let patch = selected.get(&row1).ok_or("missing row 1")?;
    /// assert_eq!(patch.data().to_dense()?.to_vec::<f64>()?, vec![0.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_selected(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection(other, center, options.into(), Some(&wanted), None)
    }

    /// `initial`, when given, warm-starts the Fit of each wanted output formed
    /// by one pair (see [`Self::contract_selected_from_initial`]).
    fn contract_with_selection(
        &self,
        other: &Self,
        center: &V,
        options: PartitionedContractionOptions,
        wanted: Option<&FxHashSet<Projector>>,
        initial: Option<&Self>,
    ) -> Result<Self> {
        let group_sum = options.resolved_group_sum();
        let group_sum_limit_bytes = options.group_sum_limit_bytes;
        let options = options.contraction;
        validate_contraction_options(&options)?;
        if initial.is_some() {
            warm_start::ensure_fit_method(&options)?;
        }
        let truncation = truncation_options_from_contraction(&options);
        validate_group_sum_options(group_sum, truncation, "contract")?;
        self.validate_contents()?;
        other.validate_contents()?;
        nonempty_templates(self, other)?;
        let Some((_, _, output_sites)) = prepare_contraction(self, other, center)? else {
            return Err(PartitionedTreeTNError::Empty);
        };
        let derived_coverage =
            derive_contraction_coverage(self.coverage(), other.coverage(), &output_sites)?;
        let result_coverage = if let Some(wanted_set) = wanted {
            let mut canonical_wanted: Vec<Projector> = wanted_set.iter().cloned().collect();
            canonical_wanted.sort_by(Projector::canonical_cmp);
            for projector in &canonical_wanted {
                ensure_covered(projector, derived_coverage.as_deref())?;
            }
            ensure_contraction_derived_allowed(
                self.derived_regions(),
                other.derived_regions(),
                &output_sites,
                Some(&canonical_wanted),
            )?;
            Some(canonical_wanted)
        } else {
            ensure_contraction_derived_allowed(
                self.derived_regions(),
                other.derived_regions(),
                &output_sites,
                None,
            )?;
            derived_coverage
        };

        // Group the pairwise contributions by output projector. Pairs come in
        // logical patch-key order, with content digests breaking metadata ties,
        // so the order is independent of the input HashMap iteration order.
        type Contribution<'a, V> = (
            &'a SubDomainTreeTN<V>,
            &'a SubDomainTreeTN<V>,
            SubDomainTreeTN<V>,
        );
        let mut groups: Vec<(Projector, Vec<Contribution<'_, V>>)> = Vec::new();
        let mut positions: FxHashMap<Projector, usize> = FxHashMap::default();
        for (left, right, contracted) in
            self.contract_pairs(other, center, &options, wanted, initial)?
        {
            let projector = contracted.projector().clone();
            match positions.get(&projector) {
                Some(&position) => groups[position].1.push((left, right, contracted)),
                None => {
                    positions.insert(projector.clone(), groups.len());
                    groups.push((projector, vec![(left, right, contracted)]));
                }
            }
        }

        // Exact-add each completed group with strict TreeTN addition, then
        // truncate the group once (a single contribution is already the
        // per-pair contraction result, except an exact unit-bond pair whose
        // bond dimension exceeds `options.max_bond_dim`). This replaces
        // repeated add-and-truncate, which was order dependent and
        // re-approximated the sum at every contribution.
        sort_by_patch_order(
            &mut groups,
            |(_, left), (_, right)| {
                left.first()
                    .map(|(_, _, s)| s.patch_order_key())
                    .cmp(&right.first().map(|(_, _, s)| s.patch_order_key()))
            },
            |(_, contributions)| {
                contributions
                    .first()
                    .and_then(|(_, _, s)| s.content_digest())
            },
        );
        // Check every group against the limit before building any sum, so a
        // refused group costs no sum or truncation of the groups before it.
        for (_, contributions) in &groups {
            let terms: Vec<_> = contributions.iter().map(|(_, _, s)| s).collect();
            SubDomainTreeTN::ensure_group_sum_within(
                &terms,
                group_sum,
                truncation,
                group_sum_limit_bytes,
                "contract",
            )?;
        }
        let mut subdomains = Vec::with_capacity(groups.len());
        for (_, mut contributions) in groups {
            if contributions.len() == 1 {
                if let Some((left, right, mut single)) = contributions.pop() {
                    if left.max_bond_dim() == 1 || right.max_bond_dim() == 1 {
                        if left.has_implicit_identity_nodes() || right.has_implicit_identity_nodes()
                        {
                            crate::subdomain_tree_tn::implicit_identity::truncate_single_unit_bond_implicit_identity(
                                &mut single,
                                left,
                                right,
                                center,
                                &options,
                                None,
                            )?;
                        } else if options
                            .max_bond_dim
                            .is_some_and(|cap| single.max_bond_dim() > cap)
                        {
                            single.truncate(center, truncation)?;
                        }
                    }
                    subdomains.push(single);
                }
                continue;
            }
            let terms: Vec<_> = contributions.iter().map(|(_, _, s)| s).collect();
            let combined = SubDomainTreeTN::sum_group_checked(
                &terms, center, group_sum, truncation, "contract",
            )?;
            subdomains.push(combined);
        }

        // Build and validate the complete result partition once at the end. An
        // overlapping non-identical output projector is rejected here;
        // `contract` avoids that by refining its operands first, and
        // `contract_selected` reports it.
        let result = PartitionedTreeTN::from_subdomains(subdomains)?;
        Ok(result.with_canonical_coverage(result_coverage))
    }

    /// Contract the compatible patch pairs of `self` and `other` whose output
    /// projector is in `wanted` (every compatible pair when `wanted` is
    /// `None`), in logical left-then-right patch-key order.
    ///
    /// Each pair's output projector is predicted before contraction from the
    /// projector intersection and the output site space, which is shared by
    /// every pair because all patches of a partition have the same site
    /// indices. Returns each contracted pair with its contribution; an empty
    /// operand gives no pairs. The operand checks of [`Self::contract`] run
    /// once on the patch templates, so a selection that skips every pair
    /// still reports an invalid center, topology, dtype, or site assignment.
    /// With `initial`, the Fit of a pair that alone forms its output starts
    /// from that output's patch in `initial` (see
    /// [`Self::contract_selected_from_initial`]); without it every Fit starts
    /// from its zip-up start.
    pub(crate) fn contract_pairs<'a>(
        &'a self,
        other: &'a Self,
        center: &V,
        options: &ContractionOptions,
        wanted: Option<&FxHashSet<Projector>>,
        initial: Option<&Self>,
    ) -> Result<Vec<ContractedPair<'a, V>>> {
        let mut contracted = Vec::new();
        let mut contract_pair = |(left, right, output): PlannedPair<'a, V>,
                                 seed: Option<&SubDomainTreeTN<V>>|
         -> Result<()> {
            #[cfg(test)]
            CONTRACTED_PAIRS.with(|count| count.set(count.get() + 1));
            let Some(contribution) = left
                .contract_partition_pair(right, center, options.clone(), seed)
                .map_err(|error| error.naming_output(&output))?
            else {
                return Ok(());
            };
            debug_assert_eq!(
                contribution.projector(),
                &output,
                "predicted output projector differs from the contracted pair's"
            );
            contracted.push((left, right, contribution));
            Ok(())
        };
        if initial.is_none() {
            self.for_each_planned_pair(other, center, wanted, |pair| contract_pair(pair, None))?;
            return Ok(contracted);
        }
        // A seed depends on how many pairs form its output, which is known
        // only once every pair is planned: plan once, then contract.
        let mut planned = Vec::new();
        self.for_each_planned_pair(other, center, wanted, |pair| {
            planned.push(pair);
            Ok(())
        })?;
        let seeds: Vec<_> = {
            let mut pairs_per_output: FxHashMap<&Projector, usize> = FxHashMap::default();
            for (_, _, output) in &planned {
                *pairs_per_output.entry(output).or_default() += 1;
            }
            planned
                .iter()
                .map(|(_, _, output)| {
                    let pairs = pairs_per_output.get(output).copied().unwrap_or_default();
                    warm_start::warm_start_seed(initial, output, pairs)
                })
                .collect()
        };
        for (pair, seed) in planned.into_iter().zip(seeds) {
            contract_pair(pair, seed)?;
        }
        Ok(contracted)
    }

    /// Plan compatible pairs in the same logical left-then-right order as
    /// `contract_pairs`, preserving template validation even for an empty selection.
    /// Each pair is passed to `visit` without retaining a second full pair list.
    pub(crate) fn for_each_planned_pair<'a>(
        &'a self,
        other: &'a Self,
        center: &V,
        wanted: Option<&FxHashSet<Projector>>,
        mut visit: impl FnMut(PlannedPair<'a, V>) -> Result<()>,
    ) -> Result<()> {
        let Some((_, _, output_sites)) = prepare_contraction(self, other, center)? else {
            return Ok(());
        };

        let left_patches = self.ordered_patches();
        let right_patches = other.ordered_patches();
        // The index returns the overlapping right patches by position, so pairs
        // keep the left-then-right logical order of the pairwise loop.
        let right_projectors: Vec<&Projector> = right_patches
            .iter()
            .map(|right| right.projector())
            .collect();
        let right_index = ProjectorIndex::new(&right_projectors);
        let any_implicit =
            self.has_implicit_identity_patches() || other.has_implicit_identity_patches();
        for left in left_patches {
            for position in right_index.overlapping(left.projector()) {
                let right = right_patches[position];
                let Some(merged) = left.projector().intersection(right.projector()) else {
                    continue;
                };
                let output = if any_implicit {
                    let pair_out = contraction_output_site_indices(left.data(), right.data())?;
                    merged.filter_indices(&pair_out)
                } else {
                    merged.filter_indices(&output_sites)
                };
                if wanted.is_some_and(|wanted| !wanted.contains(&output)) {
                    continue;
                }
                visit((left, right, output))?;
            }
        }
        Ok(())
    }

    /// Sum eager patches in logical patch-key order.
    ///
    /// This is [`Self::to_treetn_with`] with [`SumEngine::Binary`]: the patches
    /// are added one by one with strict [`TreeTN::add`]. The full tensor is
    /// never materialized densely.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::OutsideCoverage`] when the partition
    /// has a partial coverage that does not cover the whole domain,
    /// [`PartitionedTreeTNError::Empty`] when there are no patches,
    /// typed invariant errors for invalid metadata, or [`PartitionedTreeTNError::TreeTN`]
    /// when strict TreeTN addition fails.
    pub fn to_treetn(&self) -> Result<TreeTN<tensor4all_core::IdxTensor, V>> {
        Ok(self.to_treetn_with(SumEngine::Binary)?.network)
    }

    /// Sum eager patches in logical patch-key order, building the sum with the
    /// method `engine` chooses, and report which method ran.
    ///
    /// The sum is exact; its bond dimensions are the sums of the patches' bond
    /// dimensions. Distinct patch keys have stable traversal and direct-sum
    /// construction order. Patches that share the logical index and projector
    /// key are then ordered by a content digest of their payloads, computed
    /// without materializing them and only for such a tie, so an input without
    /// metadata ties pays no linear payload pass. Patches that also tie on
    /// content have unspecified relative order: either their payloads are
    /// numerically identical, so any order gives the same bits, or a payload
    /// could not be fingerprinted without materializing it, or two payloads
    /// collided in the 64-bit digest; the last two leave reproducibility to the
    /// structural key components.
    ///
    /// # Arguments
    /// * `engine` - How the sum is built ([`SumEngine`]). [`SumEngine::Binary`]
    ///   adds the patches one by one, which [`Self::to_treetn`] uses; it assumes
    ///   few patches. [`SumEngine::Nary`] builds the sum in one pass, much
    ///   faster for many patches, and [`SumEngine::NaryWithin`] does so only
    ///   while the estimated size of the sum fits its limit.
    ///
    /// # Returns
    /// The sum ([`ExactSum::network`]), whether the N-ary method built it
    /// ([`ExactSum::used_nary`]), and the size estimate that a
    /// `NaryWithin` limit is compared with ([`ExactSum::estimated_nary_bytes`]).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::OutsideCoverage`] when the partition
    /// has a partial coverage that does not cover the whole domain,
    /// [`PartitionedTreeTNError::Empty`] when there are no patches,
    /// typed invariant errors for invalid metadata, or [`PartitionedTreeTNError::TreeTN`]
    /// when building the sum fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{SumEngine, TreeTN};
    ///
    /// // A vector over x split into its two entries.
    /// let x = DynIndex::new_dyn(2);
    /// let vector = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let parts = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(vector.clone(), Projector::from_pairs([(x.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(vector, Projector::from_pairs([(x, 1)])?)?,
    /// ])?;
    ///
    /// let sum = parts.to_treetn_with(SumEngine::Nary)?;
    /// assert!(sum.used_nary);
    /// // One node of 2 elements, 16 bytes each.
    /// assert_eq!(sum.estimated_nary_bytes, 2 * 16);
    /// assert_eq!(sum.network.to_dense()?.to_vec::<f64>()?, vec![3.0, 4.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_treetn_with(
        &self,
        engine: SumEngine,
    ) -> Result<ExactSum<tensor4all_core::IdxTensor, V>> {
        self.validate_contents()?;
        self.ensure_no_implicit_identity("to_treetn")?;
        ensure_covered(&Projector::new(), self.coverage())?;
        ensure_no_derived_regions(self.derived_regions())?;
        if self.is_empty() {
            return Err(PartitionedTreeTNError::Empty);
        }

        let data: Vec<_> = self
            .ordered_entries()
            .into_iter()
            .map(|(_, patch)| patch.data())
            .collect();
        TreeTN::exact_sum(&data, engine).map_err(PartitionedTreeTNError::from)
    }

    pub(crate) fn has_implicit_identity_patches(&self) -> bool {
        self.data
            .values()
            .any(SubDomainTreeTN::has_implicit_identity_nodes)
    }

    pub(crate) fn union_node_sites(&self) -> std::collections::BTreeMap<V, Vec<DynIndex>> {
        let mut union: std::collections::BTreeMap<V, Vec<DynIndex>> =
            std::collections::BTreeMap::new();
        for patch in self.ordered_patches() {
            let mut names = patch.data().node_names();
            names.sort();
            for name in names {
                let entry = union.entry(name.clone()).or_default();
                if let Some(sites) = patch.data().node_site_indices(&name) {
                    for site in sites {
                        if !entry.contains(&site) {
                            entry.push(site);
                        }
                    }
                }
            }
        }
        union
    }

    pub(crate) fn ensure_no_implicit_identity(&self, operation: &'static str) -> Result<()> {
        if self.has_implicit_identity_patches() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation,
                reason: "operation requires explicit site dimensions on all nodes",
            });
        }
        Ok(())
    }

    pub(crate) fn validate_contents(&self) -> Result<()> {
        let references: Vec<_> = self.data.values().collect();
        validate_candidate_set(&references)
    }
}

fn validate_candidate_structure_and_dtype<V>(candidates: &[&SubDomainTreeTN<V>]) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    for candidate in candidates {
        candidate.validate_invariants()?;
    }

    if let Some(template) = candidates.first() {
        let any_implicit = candidates.iter().any(|c| c.has_implicit_identity_nodes());
        if any_implicit {
            let mut node_sites: std::collections::BTreeMap<V, Vec<DynIndex>> =
                std::collections::BTreeMap::new();
            let mut index_owner: FxHashMap<DynIndex, (V, usize)> = FxHashMap::default();
            for candidate in candidates {
                ensure_same_topology(template.data(), candidate.data())?;
                ensure_same_dtype(template.scalar_kind()?, candidate.scalar_kind()?)?;
                for name in candidate.data().node_names() {
                    if candidate.is_implicit_identity(&name) {
                        continue;
                    }
                    let sites = candidate
                        .data()
                        .node_site_indices(&name)
                        .unwrap_or_default();
                    if !sites.is_empty() {
                        if let Some(existing) = node_sites.get(&name) {
                            if existing.len() != sites.len()
                                || sites.iter().any(|s| !existing.contains(s))
                            {
                                return Err(PartitionedTreeTNError::SiteIndexMismatch);
                            }
                        } else {
                            node_sites.insert(name.clone(), sites.clone());
                        }
                    }
                    for site in sites {
                        if let Some((owner, dim)) = index_owner.get(&site) {
                            if owner != &name || *dim != site.dim {
                                return Err(PartitionedTreeTNError::SiteIndexMismatch);
                            }
                        } else {
                            index_owner.insert(site.clone(), (name.clone(), site.dim));
                        }
                    }
                }
            }
        } else {
            for candidate in candidates.iter().skip(1) {
                ensure_same_tree_structure(template.data(), candidate.data())?;
                ensure_same_dtype(template.scalar_kind()?, candidate.scalar_kind()?)?;
            }
        }
    }
    Ok(())
}

fn validate_candidate_set<V>(candidates: &[&SubDomainTreeTN<V>]) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_candidate_structure_and_dtype(candidates)?;

    let projectors: Vec<&Projector> = candidates.iter().map(|c| c.projector()).collect();
    if has_overlapping_pair(&projectors, true) {
        return Err(PartitionedTreeTNError::OverlappingProjectors);
    }
    Ok(())
}

fn nonempty_templates<'a, V>(
    left: &'a PartitionedTreeTN<V>,
    right: &'a PartitionedTreeTN<V>,
) -> Result<(&'a SubDomainTreeTN<V>, &'a SubDomainTreeTN<V>)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let left_template = left
        .data
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    let right_template = right
        .data
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    Ok((left_template, right_template))
}

/// Run the pair-independent contraction checks and return the patch templates
/// with the contraction's output site space, or `None` for an empty operand.
fn prepare_contraction<'a, V>(
    left: &'a PartitionedTreeTN<V>,
    right: &'a PartitionedTreeTN<V>,
    center: &V,
) -> Result<Option<ContractionPreparation<'a, V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (Some(left_template), Some(right_template)) =
        (left.data.values().next(), right.data.values().next())
    else {
        return Ok(None);
    };
    ensure_same_topology(left_template.data(), right_template.data())?;
    ensure_same_dtype(left_template.scalar_kind()?, right_template.scalar_kind()?)?;
    let any_implicit =
        left.has_implicit_identity_patches() || right.has_implicit_identity_patches();
    if any_implicit {
        use tensor4all_core::IndexLike;
        let left_union = left.union_node_sites();
        let right_union = right.union_node_sites();
        for (l_node, l_sites) in &left_union {
            for l_idx in l_sites {
                for (r_node, r_sites) in &right_union {
                    for r_idx in r_sites {
                        if l_idx == r_idx && l_idx.dim != r_idx.dim {
                            return Err(PartitionedTreeTNError::SiteIndexMismatch);
                        }
                        if l_idx.is_contractable(r_idx) && l_node != r_node {
                            return Err(PartitionedTreeTNError::SiteIndexMismatch);
                        }
                    }
                }
            }
        }
    } else {
        validate_contraction_site_assignment(left_template.data(), right_template.data())?;
    }
    ensure_center(left_template.data(), center)?;
    ensure_center(right_template.data(), center)?;
    let output_sites = if any_implicit {
        use tensor4all_core::IndexLike;
        let left_all: Vec<DynIndex> = left.union_node_sites().into_values().flatten().collect();
        let right_all: Vec<DynIndex> = right.union_node_sites().into_values().flatten().collect();
        let mut out: Vec<DynIndex> = left_all
            .iter()
            .filter(|idx| !right_all.iter().any(|other| idx.is_contractable(other)))
            .cloned()
            .collect();
        for idx in &right_all {
            if !left_all.iter().any(|other| idx.is_contractable(other)) && !out.contains(idx) {
                out.push(idx.clone());
            }
        }
        out
    } else {
        contraction_output_site_indices(left_template.data(), right_template.data())?
    };
    Ok(Some((left_template, right_template, output_sites)))
}

/// Every projector that fixes each index of `indices` to every coordinate.
/// Number of projectors [`value_grid`] returns for `indices`, saturating at
/// `usize::MAX`.
fn grid_len(indices: &[DynIndex]) -> usize {
    indices
        .iter()
        .fold(1usize, |len, index| len.saturating_mul(index.dim))
}

/// Per-operand refinement layouts and original derived coverage computed by
/// [`PartitionedTreeTN::contract_refinement_layouts`].
pub(super) struct ContractRefinementLayouts {
    pub(super) left: Vec<Projector>,
    pub(super) right: Vec<Projector>,
    pub(super) derived_coverage: Option<Vec<Projector>>,
}

/// Compute the canonical common refinement of `projectors` ordered by
/// `canonical_index_cmp`.
///
/// When `limit` is `Some(max_cells)`, accumulation and splitting stop with
/// [`PartitionedTreeTNError::RefinementTooLarge`] only once a lower bound on
/// the final cell count exceeds `max_cells`.
pub(crate) fn common_refinement_of_projectors(
    projectors: &[Projector],
    limit: Option<usize>,
) -> Result<Vec<Projector>> {
    common_refinement_of_projectors_ordered(projectors, limit, &canonical_index_cmp)
}

/// Compute the common refinement of `projectors` using `index_cmp` to order
/// both patches and split axes.
///
/// When `limit` is `Some(max_cells)`, accumulation and splitting stop with
/// [`PartitionedTreeTNError::RefinementTooLarge`] only once a lower bound on
/// the final cell count exceeds `max_cells` (checked against the union of later
/// cells via [`first_uncovered_in`], so dimension-1 indices and multi-cell
/// covers never cause false rejections at the exact limit).
///
/// Each child cell in the split loop keeps only the patches still compatible
/// with its parent (initialized via [`ProjectorIndex`]), preserving ascending
/// patch order so the chosen split matches a full scan.
pub(crate) fn common_refinement_of_projectors_ordered<F>(
    projectors: &[Projector],
    limit: Option<usize>,
    index_cmp: &F,
) -> Result<Vec<Projector>>
where
    F: Fn(&DynIndex, &DynIndex) -> Ordering,
{
    let mut patches: Vec<Projector> = projectors.to_vec();
    patches.sort_by(|left, right| left.cmp_by(right, index_cmp));

    // `DynIndex` equality excludes the dimension, so an identity-matching
    // index with two dimensions would otherwise enumerate different
    // complements depending on which operand came first. Deduplicate only after
    // checking every entry's dimension.
    let mut dimensions: FxHashMap<DynIndex, usize> = FxHashMap::default();
    for patch in &patches {
        for (index, _) in patch.iter() {
            match dimensions.get(index) {
                Some(dim) if *dim != index.dim => {
                    return Err(PartitionedTreeTNError::SiteIndexMismatch);
                }
                Some(_) => {}
                None => {
                    dimensions.insert(index.clone(), index.dim);
                }
            }
        }
    }
    patches.dedup();

    // Extra cells `piece.split_by_with_order(other, index_cmp)` would add
    // without allocating them. Returns `None` when the two projectors conflict.
    let split_growth = |piece: &Projector, other: &Projector| -> Option<usize> {
        if !piece.is_compatible_with(other) {
            return None;
        }
        let extra = other
            .iter()
            .filter(|(index, _)| !piece.is_projected_at(index))
            .fold(0usize, |acc, (index, _)| {
                acc.saturating_add(index.dim.saturating_sub(1))
            });
        Some(extra)
    };

    // Accumulate every patch's uncovered part, so `cells` always holds a
    // disjoint cover of the patches seen so far and no part is added twice.
    // Record each cell's originating patch index so the split loop only
    // considers patches with a strictly larger index.
    let mut cells: Vec<Projector> = Vec::new();
    let mut cell_origin: Vec<usize> = Vec::new();
    for (patch_pos, patch) in patches.iter().enumerate() {
        let mut pending = vec![patch.clone()];
        for (cell_pos, cell) in cells.iter().enumerate() {
            if pending.is_empty() {
                break;
            }
            let Some(max_cells) = limit else {
                pending = pending
                    .into_iter()
                    .flat_map(|piece| match piece.split_by_with_order(cell, index_cmp) {
                        Some(pieces) => pieces.into_iter().skip(1).collect(),
                        None => vec![piece],
                    })
                    .collect();
                continue;
            };
            let later = &cells[cell_pos + 1..];
            let mut next_pending: Vec<Projector> = Vec::new();
            for piece in pending {
                let Some(extra) = split_growth(&piece, cell) else {
                    next_pending.push(piece);
                    continue;
                };
                // Skipping the intersection leaves `extra` uncovered pieces.
                let projected = cells
                    .len()
                    .saturating_add(next_pending.len())
                    .saturating_add(extra);
                if projected <= max_cells {
                    if let Some(pieces) = piece.split_by_with_order(cell, index_cmp) {
                        next_pending.extend(pieces.into_iter().skip(1));
                    } else {
                        next_pending.push(piece);
                    }
                    continue;
                }
                // Count only pieces genuinely uncovered by the union of `later`
                // before rejecting, avoiding false rejections from dimension-1
                // indices or multi-cell covers.
                let uncovered_pending = |queued: &[Projector]| {
                    queued
                        .iter()
                        .filter(|item| first_uncovered_in(item, later).is_some())
                        .count()
                };
                if !later.iter().any(|other| other.is_compatible_with(&piece)) {
                    let lower_bound = cells
                        .len()
                        .saturating_add(uncovered_pending(&next_pending))
                        .saturating_add(extra);
                    ensure_refinement_within(lower_bound, max_cells)?;
                    if let Some(pieces) = piece.split_by_with_order(cell, index_cmp) {
                        next_pending.extend(pieces.into_iter().skip(1));
                    } else {
                        next_pending.push(piece);
                    }
                    continue;
                }
                let free: Vec<(DynIndex, usize)> = cell
                    .entries_sorted_by(index_cmp)
                    .into_iter()
                    .filter(|(index, _)| !piece.is_projected_at(index))
                    .map(|(index, value)| (index.clone(), value))
                    .collect();
                let base: Vec<(DynIndex, usize)> = piece
                    .iter()
                    .map(|(index, &value)| (index.clone(), value))
                    .collect();
                let mut prefix: Vec<(DynIndex, usize)> = Vec::new();
                let mut base_uncovered: Option<usize> = None;
                for (index, value) in free {
                    for alternative in 0..index.dim {
                        if alternative == value {
                            continue;
                        }
                        let candidate = Projector::from_entries(
                            base.iter()
                                .cloned()
                                .chain(prefix.iter().cloned())
                                .chain([(index.clone(), alternative)]),
                        );
                        if first_uncovered_in(&candidate, later).is_none() {
                            continue;
                        }
                        next_pending.push(candidate);
                        let tentative = cells.len().saturating_add(next_pending.len());
                        if tentative > max_cells {
                            let count = *base_uncovered
                                .get_or_insert_with(|| uncovered_pending(&next_pending));
                            let lower_bound = cells.len().saturating_add(count);
                            ensure_refinement_within(lower_bound, max_cells)?;
                            base_uncovered = Some(count.saturating_add(1));
                        }
                    }
                    prefix.push((index, value));
                }
            }
            pending = next_pending;
        }
        if let Some(max_cells) = limit {
            ensure_refinement_within(cells.len().saturating_add(pending.len()), max_cells)?;
        }
        cells.extend(pending);
        cell_origin.resize(cells.len(), patch_pos);
    }

    // Initialize each cell's compatible-patch list in ascending canonical patch
    // order using `ProjectorIndex`.
    let patch_refs: Vec<&Projector> = patches.iter().collect();
    let patch_index = ProjectorIndex::new(&patch_refs);
    let mut work: Vec<(Projector, Vec<usize>)> = cells
        .into_iter()
        .zip(cell_origin)
        .map(|(cell, origin)| {
            let mut compat: Vec<usize> = patch_index
                .overlapping(&cell)
                .into_iter()
                .filter(|&patch_pos| patch_pos > origin)
                .collect();
            compat.sort_unstable();
            (cell, compat)
        })
        .collect();

    // Split until every cell lies inside or outside every patch. Each split
    // replaces a cell with disjoint children that inherit only the remaining
    // patches compatible with them.
    loop {
        let mut split = false;
        let total = work.len();
        let mut next: Vec<(Projector, Vec<usize>)> = Vec::with_capacity(total);
        for (position, (cell, compat)) in work.into_iter().enumerate() {
            let remaining = total - position - 1;
            let mut chosen: Option<(Vec<Projector>, usize)> = None;
            for (offset, &patch_pos) in compat.iter().enumerate() {
                let patch = &patches[patch_pos];
                let Some(extra) = split_growth(&cell, patch) else {
                    continue;
                };
                if extra == 0 {
                    let changes = patch
                        .projected_indices()
                        .any(|index| !cell.is_projected_at(index));
                    if !changes {
                        continue;
                    }
                } else if let Some(max_cells) = limit {
                    // Splitting replaces `cell` with `1 + extra` pieces.
                    let projected = next
                        .len()
                        .saturating_add(1)
                        .saturating_add(remaining)
                        .saturating_add(extra);
                    ensure_refinement_within(projected, max_cells)?;
                }
                if let Some(pieces) = cell.split_by_with_order(patch, index_cmp) {
                    if pieces.first() != Some(&cell) {
                        chosen = Some((pieces, offset + 1));
                        break;
                    }
                }
            }
            match chosen {
                Some((pieces, tail_start)) => {
                    split = true;
                    // Every patch before `tail_start` conflicted with `cell`,
                    // already contained `cell`, or is the patch that split it;
                    // only compatible patches from `compat[tail_start..]` can
                    // still split a child cell.
                    for child in pieces {
                        let child_compat: Vec<usize> = compat[tail_start..]
                            .iter()
                            .copied()
                            .filter(|&patch_pos| child.is_compatible_with(&patches[patch_pos]))
                            .collect();
                        next.push((child, child_compat));
                    }
                }
                None => next.push((cell, Vec::new())),
            }
        }
        work = next;
        if !split {
            break;
        }
    }

    let mut result: Vec<Projector> = work.into_iter().map(|(cell, _)| cell).collect();
    result.sort_by(|left, right| left.cmp_by(right, index_cmp));
    Ok(result)
}

fn ensure_refinement_within(atoms: usize, limit: usize) -> Result<()> {
    if atoms > limit {
        return Err(PartitionedTreeTNError::RefinementTooLarge { atoms, limit });
    }
    Ok(())
}

/// Collect fixed full index identities in the shared refinement-grid order.
pub(crate) fn fixed_projector_indices(projectors: &[Projector]) -> Vec<DynIndex> {
    let mut fixed = Vec::new();
    for projector in projectors {
        for index in projector.projected_indices() {
            if !fixed.contains(index) {
                fixed.push(index.clone());
            }
        }
    }
    fixed.sort_by(canonical_index_cmp);
    fixed
}

/// Check the entire candidate grid before allocating any projector cells.
pub(crate) fn bounded_value_grid(indices: &[DynIndex], limit: usize) -> Result<Vec<Projector>> {
    ensure_refinement_within(grid_len(indices), limit)?;
    // A caller may explicitly set an unlimited atom budget. Saturating count
    // estimates still must not turn an overflowing Vec layout into allocation.
    let count = indices.iter().try_fold(1usize, |count, index| {
        count
            .checked_mul(index.dim)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)
    })?;
    let bytes = count
        .checked_mul(std::mem::size_of::<Projector>())
        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    if bytes > isize::MAX as usize {
        return Err(PartitionedTreeTNError::LogicalParameterCountOverflow);
    }
    Ok(value_grid(indices))
}

fn value_grid(indices: &[DynIndex]) -> Vec<Projector> {
    let mut grid = vec![Projector::new()];
    for index in indices {
        let mut next = Vec::with_capacity(grid.len() * index.dim);
        for projector in &grid {
            for value in 0..index.dim {
                next.push(Projector::from_entries(
                    projector
                        .iter()
                        .map(|(fixed, &coordinate)| (fixed.clone(), coordinate))
                        .chain([(index.clone(), value)]),
                ));
            }
        }
        grid = next;
    }
    grid
}

fn ensure_union_disjoint<V>(
    left: &FxHashMap<Projector, SubDomainTreeTN<V>>,
    right: &FxHashMap<Projector, SubDomainTreeTN<V>>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let left: Vec<&Projector> = left.keys().collect();
    let right: Vec<&Projector> = right.keys().collect();
    if sets_overlap(&left, &right, true) {
        return Err(PartitionedTreeTNError::OverlappingProjectors);
    }
    Ok(())
}

fn truncation_options_from_contraction(options: &ContractionOptions) -> TruncationOptions {
    let mut truncation = TruncationOptions::default();
    if let Some(max_bond_dim) = options.max_bond_dim {
        truncation = truncation.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = options.svd_policy {
        truncation = truncation.with_svd_policy(policy);
    }
    truncation
}

/// Sort `(projector, patch)` entries into canonical patch order.
fn sort_entries<P, Q, V>(entries: &mut Vec<(P, Q)>)
where
    Q: std::borrow::Borrow<SubDomainTreeTN<V>>,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    sort_by_patch_order(
        entries,
        |(_, left), (_, right)| {
            left.borrow()
                .patch_order_key()
                .cmp(right.borrow().patch_order_key())
        },
        |(_, patch)| patch.borrow().content_digest(),
    );
}

/// Consumes the partition, yielding its patches in canonical patch order (see
/// [`PartitionedTreeTN::iter`]).
impl<V> IntoIterator for PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    type Item = (Projector, SubDomainTreeTN<V>);
    type IntoIter = std::vec::IntoIter<(Projector, SubDomainTreeTN<V>)>;

    fn into_iter(self) -> Self::IntoIter {
        let mut entries: Vec<_> = self.data.into_iter().collect();
        sort_entries::<_, _, V>(&mut entries);
        entries.into_iter()
    }
}

/// Borrows the patches in canonical patch order (see [`PartitionedTreeTN::iter`]).
impl<'a, V> IntoIterator for &'a PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    type Item = (&'a Projector, &'a SubDomainTreeTN<V>);
    type IntoIter = std::vec::IntoIter<(&'a Projector, &'a SubDomainTreeTN<V>)>;

    fn into_iter(self) -> Self::IntoIter {
        self.ordered_entries().into_iter()
    }
}

impl<V> TensorErrorType for PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    type Error = TensorVectorSpaceError;
}

impl<V> TensorIndex for PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    type Index = DynIndex;

    /// Return the site indices in the same order as [`Self::to_dense`].
    fn external_indices(&self) -> Vec<Self::Index> {
        self.values()
            .next()
            .map(extract_ordered_site_indices)
            .or_else(|| self.site_indices.clone())
            .unwrap_or_default()
    }

    fn replaceind(
        &self,
        old_index: &Self::Index,
        new_index: &Self::Index,
    ) -> std::result::Result<Self, Self::Error> {
        self.validate_contents().map_err(anyhow::Error::new)?;
        let mut data = FxHashMap::with_capacity_and_hasher(self.data.len(), Default::default());
        for (projector, patch) in &self.data {
            let new_tree = patch
                .data()
                .replaceind(old_index, new_index)
                .map_err(PartitionedTreeTNError::from)
                .map_err(anyhow::Error::new)?;
            let mut new_proj = projector.clone();
            if let Some(coord) = new_proj.remove(old_index) {
                new_proj
                    .insert(new_index.clone(), coord)
                    .map_err(anyhow::Error::new)?;
            }
            let rebuilt = if let Some(imp) = patch.implicit_identity_nodes() {
                SubDomainTreeTN::with_implicit_identity_nodes(
                    new_tree,
                    new_proj.clone(),
                    imp.iter().cloned(),
                )
            } else {
                SubDomainTreeTN::new(new_tree, new_proj.clone())
            }
            .map_err(anyhow::Error::new)?;
            data.insert(new_proj, rebuilt);
        }
        let coverage = match &self.coverage {
            None => None,
            Some(cov) => {
                let mut renamed = Vec::with_capacity(cov.len());
                for projector in cov {
                    let mut new_proj = projector.clone();
                    if let Some(coord) = new_proj.remove(old_index) {
                        new_proj
                            .insert(new_index.clone(), coord)
                            .map_err(anyhow::Error::new)?;
                    }
                    renamed.push(new_proj);
                }
                Some(canonicalize_coverage(renamed))
            }
        };
        let mut derived_regions = Vec::with_capacity(self.derived_regions.len());
        for region in &self.derived_regions {
            let mut new_target = region.target.clone();
            if let Some(coord) = new_target.remove(old_index) {
                new_target
                    .insert(new_index.clone(), coord)
                    .map_err(anyhow::Error::new)?;
            }
            let mut new_sources = Vec::with_capacity(region.sources.len());
            for src in &region.sources {
                let mut new_src = src.clone();
                if let Some(coord) = new_src.remove(old_index) {
                    new_src
                        .insert(new_index.clone(), coord)
                        .map_err(anyhow::Error::new)?;
                }
                new_sources.push(new_src);
            }
            derived_regions.push(DerivedRegion {
                target: new_target,
                sources: new_sources,
                tag: region.tag,
                tag_name: region.tag_name.clone(),
                kind: region.kind,
            });
        }
        let derived_regions = canonicalize_derived_regions(derived_regions);
        let site_indices = self.site_indices.as_ref().map(|indices| {
            indices
                .iter()
                .map(|idx| {
                    if idx == old_index {
                        new_index.clone()
                    } else {
                        idx.clone()
                    }
                })
                .collect()
        });
        Ok(Self {
            data,
            coverage,
            derived_regions,
            site_indices,
        })
    }

    fn replace_indices(
        &self,
        old_indices: &[Self::Index],
        new_indices: &[Self::Index],
    ) -> std::result::Result<Self, Self::Error> {
        if old_indices.len() != new_indices.len() {
            return Err(anyhow::Error::new(PartitionedTreeTNError::InvalidOptions {
                operation: "PartitionedTreeTN::replace_indices",
                reason: "old_indices and new_indices must have equal length",
            })
            .into());
        }
        let mut current = self.clone();
        for (old_idx, new_idx) in old_indices.iter().zip(new_indices.iter()) {
            if old_idx != new_idx {
                current = current.replaceind(old_idx, new_idx)?;
            }
        }
        Ok(current)
    }
}

/// Vector-space operations on nonempty partitioned TreeTNs.
///
/// Patches with equal projectors pair; a patch absent on one side is treated as
/// zero. Linear combinations (`axpby`) are exact on the common refinement;
/// compression belongs in [`PartitionedTreeTN::axpby_truncated`] or in a Krylov
/// solver's truncation callback.
impl<V> TensorVectorSpace for PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn norm_squared(&self) -> std::result::Result<f64, Self::Error> {
        PartitionedTreeTN::norm_squared(self)
            .map_err(anyhow::Error::new)
            .map_err(Into::into)
    }

    fn norm(&self) -> std::result::Result<f64, Self::Error> {
        PartitionedTreeTN::norm(self)
            .map_err(anyhow::Error::new)
            .map_err(Into::into)
    }

    fn axpby(
        &self,
        a: AnyScalar,
        other: &Self,
        b: AnyScalar,
    ) -> std::result::Result<Self, Self::Error> {
        self.axpby_with(a, other, b, None, AUTOMATIC_REFINEMENT_LIMIT)
            .map_err(anyhow::Error::new)
            .map_err(Into::into)
    }

    fn scale(&self, scalar: AnyScalar) -> std::result::Result<Self, Self::Error> {
        PartitionedTreeTN::scale(self, scalar)
            .map_err(anyhow::Error::new)
            .map_err(Into::into)
    }

    fn inner_product(&self, other: &Self) -> std::result::Result<AnyScalar, Self::Error> {
        PartitionedTreeTN::inner(self, other)
            .map_err(anyhow::Error::new)
            .map_err(Into::into)
    }

    fn is_single_precision(&self) -> bool {
        self.data
            .values()
            .any(|patch| TensorVectorSpace::is_single_precision(patch.data()))
    }

    fn is_complex(&self) -> bool {
        self.data
            .values()
            .any(|patch| TensorVectorSpace::is_complex(patch.data()))
    }

    fn maxabs(&self) -> std::result::Result<f64, Self::Error> {
        Err(anyhow::Error::new(PartitionedTreeTNError::InvalidOptions {
            operation: "PartitionedTreeTN::maxabs",
            reason: "maxabs requires explicit dense materialization; use a norm-based residual",
        })
        .into())
    }

    fn min_nonzero_abs(&self) -> std::result::Result<Option<f64>, Self::Error> {
        Err(anyhow::Error::new(PartitionedTreeTNError::InvalidOptions {
            operation: "PartitionedTreeTN::min_nonzero_abs",
            reason: "min_nonzero_abs requires explicit dense materialization",
        })
        .into())
    }

    fn is_all_finite(&self) -> std::result::Result<bool, Self::Error> {
        self.validate_contents().map_err(anyhow::Error::new)?;
        for patch in self.ordered_patches() {
            if !TensorVectorSpace::is_all_finite(patch.data())
                .map_err(PartitionedTreeTNError::from)
                .map_err(anyhow::Error::new)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn validate(&self) -> std::result::Result<(), Self::Error> {
        self.validate_contents().map_err(anyhow::Error::new)?;
        if self.is_empty() {
            return Err(anyhow::Error::new(PartitionedTreeTNError::Empty).into());
        }
        for patch in self.ordered_patches() {
            TensorVectorSpace::validate(patch.data())
                .map_err(PartitionedTreeTNError::from)
                .map_err(anyhow::Error::new)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod resolved_group_sum_tests {
    use super::{GroupSum, PartitionedContractionOptions};
    use tensor4all_treetn::{PairwiseSumOrder, SumEngine};

    #[test]
    fn resolved_group_sum_honors_deprecated_sum_engine_and_explicit_precedence() {
        let default_opts = PartitionedContractionOptions::default();
        assert_eq!(
            default_opts.resolved_group_sum(),
            GroupSum::Exact(SumEngine::Binary)
        );

        #[allow(deprecated)]
        let legacy_balanced = PartitionedContractionOptions {
            sum_engine: SumEngine::Balanced,
            ..PartitionedContractionOptions::default()
        };
        assert_eq!(
            legacy_balanced.resolved_group_sum(),
            GroupSum::Exact(SumEngine::Balanced)
        );

        #[allow(deprecated)]
        let legacy_nary = PartitionedContractionOptions {
            sum_engine: SumEngine::Nary,
            ..PartitionedContractionOptions::default()
        };
        assert_eq!(
            legacy_nary.resolved_group_sum(),
            GroupSum::Exact(SumEngine::Nary)
        );

        #[allow(deprecated)]
        let explicit_exact_wins = PartitionedContractionOptions {
            sum_engine: SumEngine::Balanced,
            group_sum: GroupSum::Exact(SumEngine::Nary),
            ..PartitionedContractionOptions::default()
        };
        assert_eq!(
            explicit_exact_wins.resolved_group_sum(),
            GroupSum::Exact(SumEngine::Nary)
        );

        #[allow(deprecated)]
        let explicit_pairwise_wins = PartitionedContractionOptions {
            sum_engine: SumEngine::Nary,
            group_sum: GroupSum::Pairwise {
                order: PairwiseSumOrder::Balanced,
            },
            ..PartitionedContractionOptions::default()
        };
        assert_eq!(
            explicit_pairwise_wins.resolved_group_sum(),
            GroupSum::Pairwise {
                order: PairwiseSumOrder::Balanced,
            }
        );

        #[allow(deprecated)]
        let explicit_fit_wins = PartitionedContractionOptions {
            sum_engine: SumEngine::Balanced,
            group_sum: GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential),
            ..PartitionedContractionOptions::default()
        };
        assert_eq!(
            explicit_fit_wins.resolved_group_sum(),
            GroupSum::fit_with_pairwise_seed(PairwiseSumOrder::Sequential)
        );
    }
}
