//! TreeTN-general adaptive patching.
//!
//! The partition representation follows the independent Rust successor's
//! relationship to [PartitionedMPSs.jl](https://github.com/tensor4all/PartitionedMPSs.jl).
//! The default (volume-proportional, absolute squared-tail) policy follows the
//! published method “Adaptive Patching for Tensor Train Computations”
//! ([arXiv:2602.22372](https://arxiv.org/abs/2602.22372));
//! [`BudgetAllocation::Norm`] instead applies the local relative squared-tail
//! policy of [`TreeTN::truncate`](tensor4all_treetn::TreeTN::truncate). This
//! module does not implement adaptive interpolation or copy TCIAlgorithms.jl
//! code.
//! Local rank-triggered stopping is motivated by Sec. 4.3 of that paper. The
//! lazy group loop independently preserves the existing per-contribution
//! split heuristic; it does not infer a final sum's rank from one term.

mod report;

pub use report::{PatchCapRecord, PatchingReport};

use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt::Debug;
use std::hash::Hash;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::{
    group_patch_keys, template_site_positions, PartitionedTreeTN, DEFAULT_GROUP_SUM_LIMIT_BYTES,
};
use crate::projector::Projector;
use crate::subdomain_tree_tn::{
    contraction_output_site_indices, ensure_center, sort_by_patch_order,
    validate_contraction_options, ScalarKind, SubDomainContractionOutcome, SubDomainTreeTN,
};
use report::{record_dropped_patch, record_patch, ReportSink};
use tensor4all_core::{
    validate_svd_truncation_options, DiscardedNorm, DynIndex, SvdTruncationPolicy,
};
use tensor4all_treetn::{
    contraction::ContractionOptions, SumEngine, TruncationOptions, TruncationReport,
};

mod contraction_plan;

#[derive(Debug)]
struct PatchStats<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    subdomain: SubDomainTreeTN<V>,
    volume: f64,
    norm_squared: f64,
    /// Unsquared norm, computed only on reporting paths to avoid
    /// `norm_squared.sqrt()` underflow on tiny dropped or bondless patches.
    norm: Option<f64>,
}

/// Strategy used to choose the next full site index for patch splitting.
///
/// `Sequential` takes the first available index in `PatchingOptions::patch_order`.
/// `ExactParameterGain` forms, budget-truncates, and logically counts every
/// candidate's children, selecting the candidate with the smallest total.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::PatchSplitStrategy;
///
/// assert_eq!(PatchSplitStrategy::default(), PatchSplitStrategy::ExactParameterGain);
/// assert_ne!(PatchSplitStrategy::Sequential, PatchSplitStrategy::ExactParameterGain);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PatchSplitStrategy {
    /// Split the first available index from the explicit patch order.
    Sequential,
    /// Select the split with the smallest checked logical child parameter count.
    #[default]
    ExactParameterGain,
}

/// How the dimensionless [`PatchingOptions::cutoff`] is allocated to patches.
///
/// Both rules distribute the same total weight, because patch supports are
/// disjoint (`Σ V_p = V` and `Σ ||F_p||² = ||F||²`); only the distribution
/// differs. `cutoff` is therefore a cross-patch budget under `Volume`, not an
/// SVD truncation knob; use [`SvdTruncationPolicy`](tensor4all_core::SvdTruncationPolicy)
/// or `TreeTN` options for the latter.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{BudgetAllocation, PatchingOptions};
///
/// assert_eq!(BudgetAllocation::default(), BudgetAllocation::Volume);
/// assert_eq!(PatchingOptions::default().allocation, BudgetAllocation::Volume);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BudgetAllocation {
    /// Uniform absolute accuracy over the domain: patch `p` gets the absolute
    /// squared-weight budget `cutoff * ||F||² * V_p / V` and is dropped when
    /// `||F_p||²` is at most that budget.
    ///
    /// This is the default and follows arXiv:2602.22372. Small-magnitude,
    /// large-volume regions are truncated hard or dropped, while a sharp peak
    /// keeps a high relative precision and drives splits around itself.
    #[default]
    Volume,
    /// Uniform relative accuracy per patch: every patch is truncated with the
    /// actual relative squared tail-sum policy (threshold `cutoff`) of
    /// [`TreeTN::truncate`](tensor4all_treetn::TreeTN::truncate), evaluated
    /// separately at each local SVD.
    ///
    /// No patch is dropped, and no absolute budget is inherited by children:
    /// split candidates are truncated with the same relative policy. This is
    /// best effort for the whole network, like `Volume`.
    Norm,
}

/// Options for TreeTN-general adaptive patching and truncation.
///
/// The scalar truncation surface follows the ITensorMPS `cutoff` convention: a
/// dimensionless, non-negative global **discarded-weight** budget shared by
/// the patches of one operation. [`BudgetAllocation`] selects how that budget
/// is spread over the patches. Under the default [`BudgetAllocation::Volume`]
/// each patch receives the absolute squared-tail budget
/// `local_cutoff_p = cutoff * ||F||² * volume_p / total_volume`; under
/// [`BudgetAllocation::Norm`] every local SVD instead applies the relative
/// squared tail-sum cutoff `cutoff` of `TreeTN::truncate`. Either way `cutoff`
/// is a cross-patch budget, not an SVD truncation-policy knob, and is best
/// effort for the final whole-network error.
///
/// `max_bond_dim` is the post-truncation hard cap; `None` leaves the bond
/// dimension uncapped. An empty `patch_order` lets adaptive patching consider
/// all unprojected site indices in deterministic full-index order. A nonempty
/// order may be partial, but every entry must be an exact full site-index
/// identity of the input TreeTN with a compatible dimension.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     BudgetAllocation, PatchSplitStrategy, PatchingOptions, SumEngine,
///     DEFAULT_GROUP_SUM_LIMIT_BYTES,
/// };
///
/// let options = PatchingOptions::default();
/// assert_eq!(options.cutoff, 1.0e-24);
/// assert_eq!(options.allocation, BudgetAllocation::Volume);
/// assert_eq!(options.max_bond_dim, Some(100));
/// assert!(options.patch_order.is_empty());
/// assert_eq!(options.split_strategy, PatchSplitStrategy::ExactParameterGain);
/// assert_eq!(options.sum_engine, SumEngine::Binary);
/// assert_eq!(options.group_sum_limit_bytes, DEFAULT_GROUP_SUM_LIMIT_BYTES);
/// ```
#[derive(Debug, Clone)]
pub struct PatchingOptions {
    /// Dimensionless, non-negative discarded-weight budget shared across the
    /// patches of one operation.
    ///
    /// Under [`BudgetAllocation::Volume`] the whole local threshold
    /// `cutoff * ||F||² * volume_p / total_volume` is derived per operation
    /// from the operation's input norm `||F||` and applied independently at
    /// every local SVD of the patch. Under [`BudgetAllocation::Norm`] each
    /// local SVD uses the relative squared tail-sum cutoff `cutoff` instead.
    /// Smaller values retain more information. `cutoff = 0` disables threshold
    /// truncation, leaving only the hard `max_bond_dim` cap. This is best
    /// effort for the final whole-network error: reuse across several bonds or
    /// repeated truncation stages does not provide a global error bound.
    pub cutoff: f64,

    /// Rule that allocates [`Self::cutoff`] to patches.
    ///
    /// Defaults to [`BudgetAllocation::Volume`], which preserves the published
    /// volume-proportional numerics. Use [`BudgetAllocation::Norm`] for a
    /// per-patch relative accuracy that matches `TreeTN::truncate`'s relative
    /// cutoff locally.
    pub allocation: BudgetAllocation,

    /// Optional maximum retained bond dimension. `Some(0)` is invalid.
    ///
    /// This is a hard cap and takes precedence over `cutoff`. When the
    /// budget-truncated probe of a patch still exceeds this cap, adaptive
    /// patching splits the exact patch if an unprojected index is available.
    /// A patch that still exceeds the cap when no split candidate remains is
    /// truncated to the cap by the closing truncation.
    ///
    /// The result cannot tell a patch that the cap truncated from one whose
    /// exact rank equals the cap. [`add_with_patching_with_report`] and
    /// [`contract_adaptive_with_report`] name the patches the cap truncated,
    /// with their bond dimensions ([`PatchCapRecord`]); the functions without
    /// `_with_report` keep their signature and return no report.
    pub max_bond_dim: Option<usize>,

    /// Full site-index order used by [`PatchSplitStrategy::Sequential`].
    ///
    /// Entries are matched by complete index identity, including tags and
    /// prime level; an entry absent from the TreeTN is rejected.
    /// An empty order uses the completed result's node/site order. Adaptive
    /// Sequential contraction then completes its first contribution before
    /// selecting a candidate; an explicit order permits probing from the first pair.
    pub patch_order: Vec<tensor4all_core::DynIndex>,

    /// Candidate-selection strategy used for over-cap patches.
    pub split_strategy: PatchSplitStrategy,

    /// How exact sums of several patches are built: the equal-key patches
    /// [`add_with_patching`] combines, and the contributions to one output
    /// projector that [`contract_adaptive`] sums before its probe truncation.
    ///
    /// Defaults to [`SumEngine::Binary`], which adds the patches one by one and
    /// assumes few patches per sum. [`SumEngine::Nary`] builds each sum in one
    /// pass, much faster for many patches, and [`SumEngine::NaryWithin`] does
    /// so only while the estimated size of the built sum fits `limit_bytes`.
    /// The estimate is
    /// [`ExactSum::estimated_nary_bytes`](tensor4all_treetn::ExactSum::estimated_nary_bytes):
    /// for every node, the product of its site dimensions and of its summed
    /// bond dimensions, times 16 bytes. The engine changes only how a sum is
    /// built, not its value, the truncation that follows, or the split rule.
    ///
    /// A `NaryWithin` fallback to the add chain is not reported by these
    /// routines, and the [`PatchingReport`] of the `_with_report` variants
    /// covers truncation and the bond cap, not the sum engine. To see which
    /// method a given sum takes, measure it with
    /// [`TreeTN::exact_sum`](tensor4all_treetn::TreeTN::exact_sum) or
    /// [`PartitionedTreeTN::to_treetn_with`]. A reporting variant for the
    /// engine may be added when a caller needs it.
    pub sum_engine: SumEngine,

    /// Largest estimated size, in bytes, of one exact group sum: the
    /// contributions to one output projector in [`contract_adaptive`], or the
    /// equal-key input patches in [`add_with_patching`].
    ///
    /// The estimate is
    /// [`TreeTN::estimate_exact_sum_bytes`](tensor4all_treetn::TreeTN::estimate_exact_sum_bytes),
    /// taken before the sum is formed; a larger sum is refused with
    /// [`PartitionedTreeTNError::GroupSumLimit`] instead of being allocated.
    /// [`add_with_patching`] checks every equal-key group before building any
    /// sum. A group of one patch is never checked. `usize::MAX` disables the
    /// check.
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

impl Default for PatchingOptions {
    fn default() -> Self {
        Self {
            // Behavior-parity translation of the superseded global `rtol =
            // 1e-12` via `cutoff = old_rtol^2`; see the design record.
            cutoff: 1.0e-24,
            allocation: BudgetAllocation::Volume,
            max_bond_dim: Some(100),
            patch_order: Vec::new(),
            split_strategy: PatchSplitStrategy::default(),
            sum_engine: SumEngine::Binary,
            group_sum_limit_bytes: DEFAULT_GROUP_SUM_LIMIT_BYTES,
        }
    }
}

/// Add subdomains with automatic TreeTN patch splitting.
///
/// Input patches that share an equal projector key are first summed by strict
/// subdomain addition, then the result is validated as one homogeneous,
/// exact-topology partition. Over-cap patches are split along full site
/// indices and retried until no permitted split remains. The explicit `center`
/// is used for every TreeTN truncation and is never stored in the result.
///
/// # Project-first splits
///
/// As in [`contract_adaptive`], a split is only probed on a truncated value;
/// its children come from the exact addends. The probe is the patch with its
/// cutoff budget applied and no bond cap, because a capped probe cannot tell an
/// exact rank from a truncated one; it decides only whether and where to split.
/// Each child is the projection of the exact parent, compressed at a
/// dtype-scaled round-off threshold (`64 * epsilon`) so projection-created null
/// bond space is removed without spending the caller's budget. The cutoff
/// budget and the bond cap are therefore spent once, on the final leaves,
/// rather than once per split level with every level's loss inherited by all
/// leaves below it. A leaf that is already below its budget still reaches that
/// closing pass, which drops it, so the other leaves' budgets stay fractions of
/// the whole input weight.
///
/// # Arguments
///
/// * `subdomains` - Eagerly masked patches with mutually disjoint projectors.
/// * `center` - Existing named TreeTN node used as every truncation center.
/// * `options` - Discarded-weight budget and its [`BudgetAllocation`], bond
///   cap, split order, and split strategy.
///
/// # Returns
///
/// A new partition containing the retained, budget-truncated leaves. The split
/// loop stops when no unprojected split candidate remains; the final adaptive
/// truncation still applies `options.max_bond_dim` to every retained leaf. The
/// whole-network error is best effort and is not bounded by `options.cutoff`:
/// one local budget is reused at every bond of a leaf's truncation sweep.
///
/// A leaf that the cap truncated is not visible in this return value, because
/// its bonds then sit exactly at the cap like an exact rank would.
/// [`add_with_patching_with_report`] runs the same computation and reports
/// which leaves the cap truncated ([`PatchCapRecord`]).
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for invalid cutoff,
/// cap, or split-order options; [`PartitionedTreeTNError::GroupSumLimit`] when
/// the exact sum of the patches sharing one projector key would exceed
/// `options.group_sum_limit_bytes`; [`PartitionedTreeTNError::Empty`] only when a
/// nonempty operand is required by a downstream TreeTN operation;
/// [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent;
/// [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`], or
/// [`PartitionedTreeTNError::DTypeMismatch`] for inconsistent inputs;
/// [`PartitionedTreeTNError::VolumeOverflow`] or
/// [`PartitionedTreeTNError::LogicalParameterCountOverflow`] for a volume or
/// logical parameter count outside its representable range;
/// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a patch norm,
/// volume sum, or truncation budget is not finite; and typed
/// TreeTN/backend errors for masking or
/// truncation failures. No input patch is mutated.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     add_with_patching, PatchSplitStrategy, PatchingOptions, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site0 = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(2);
/// let site1 = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(
///     vec![site0.clone(), bond.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0],
/// )?;
/// let right = IdxTensor::from_dense(
///     vec![bond, site1],
///     vec![1.0_f64, 0.0, 0.0, 1.0],
/// )?;
/// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
/// let patch = SubDomainTreeTN::from_treetn(tree)?;
/// let result = add_with_patching(
///     vec![patch],
///     &0,
///     &PatchingOptions {
///         cutoff: 0.0,
///         max_bond_dim: Some(1),
///         patch_order: vec![site0],
///         split_strategy: PatchSplitStrategy::Sequential,
///         ..PatchingOptions::default()
///     },
/// )?;
/// assert_eq!(result.len(), 2);
/// assert!(result.values().all(|patch| patch.max_bond_dim() <= 1));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn add_with_patching<V>(
    subdomains: Vec<SubDomainTreeTN<V>>,
    center: &V,
    options: &PatchingOptions,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    add_with_patching_inner(subdomains, center, options, None)
}

/// Add subdomains with automatic TreeTN patch splitting, and report what the
/// bond cap truncated.
///
/// The computation, the arguments, the errors and the returned partition are
/// exactly those of [`add_with_patching`]; see there for the split rules. This
/// variant additionally returns a [`PatchingReport`] with one [`PatchCapRecord`]
/// per returned patch, so a caller can tell a patch that `options.max_bond_dim`
/// truncated from one whose exact rank equals the cap.
///
/// A patch is reported as cap-truncated when the same cutoff applied without
/// the cap retains a larger bond dimension while one of the returned patch's
/// bonds sits exactly at the cap, which is the case in which the split loop
/// ran out of `patch_order` indices. A patch whose exact rank equals the cap,
/// and one that the cutoff alone brought below it, are not reported. Each
/// [`PatchCapRecord`] also carries the Frobenius norm bound discarded by the
/// closing truncation and the share forced by `options.max_bond_dim`, and
/// [`PatchingReport::error_bound`] combines those with the round-off
/// compressions of split projections and any patches dropped by the budget
/// (counted with their whole norm and zero cap share). Reports are in canonical
/// patch order. Recording costs one extra truncation of each patch that keeps a
/// bond exactly at the cap; the discarded-norm numbers come from the sweep's
/// own singular values and add no factorization. The plain function pays
/// nothing.
///
/// # Errors
///
/// Returns the errors of [`add_with_patching`]; the report adds none.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     add_with_patching_with_report, PatchSplitStrategy, PatchingOptions, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// // A chain over bits `a, b | c` whose bond has exact rank 2 after `a` is
/// // fixed, so a cap of 1 truncates both patches with no index left to split.
/// let (a, b, c) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let bond = DynIndex::new_dyn(2);
/// let left = IdxTensor::from_dense(
///     vec![a.clone(), b, bond.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
/// )?;
/// let right = IdxTensor::from_dense(vec![bond, c], vec![1.0_f64, 0.0, 0.0, 1.0])?;
/// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
/// let options = PatchingOptions {
///     cutoff: 0.0,
///     max_bond_dim: Some(1),
///     patch_order: vec![a],
///     split_strategy: PatchSplitStrategy::Sequential,
///     ..PatchingOptions::default()
/// };
/// let (result, report) =
///     add_with_patching_with_report(vec![SubDomainTreeTN::from_treetn(tree)?], &0, &options)?;
/// assert_eq!(result.len(), 2);
/// assert_eq!(report.truncated_by_cap().count(), 2);
/// assert!(report.patches.iter().all(|record| record.bond_dims == vec![1]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn add_with_patching_with_report<V>(
    subdomains: Vec<SubDomainTreeTN<V>>,
    center: &V,
    options: &PatchingOptions,
) -> Result<(PartitionedTreeTN<V>, PatchingReport)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut sink = ReportSink::default();
    let truncated = add_with_patching_inner(subdomains, center, options, Some(&mut sink))?;
    Ok((truncated, sink.finish_add()))
}

/// The body of [`add_with_patching_with_report`], with an optional sink for the
/// cap records. `None` skips the extra truncation that decides the flag, so the
/// plain entry point really does pay nothing for the report.
fn add_with_patching_inner<V>(
    subdomains: Vec<SubDomainTreeTN<V>>,
    center: &V,
    options: &PatchingOptions,
    mut sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_patching_options(options)?;
    let subdomains = combine_equal_key_subdomains(subdomains, options)?;
    let partitioned = PartitionedTreeTN::from_subdomains(subdomains)?;
    if partitioned.is_empty() {
        return Ok(partitioned);
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;
    validate_patch_order(template, options)?;

    // Pin the reference squared norm and total volume once from the combined
    // input partition. Split and re-truncation stages reuse these two numbers so
    // under the `Volume` allocation `cutoff` keeps meaning "fraction of the
    // original weight" throughout the operation and child patches inherit
    // volume-proportional cutoffs. `Norm` needs neither value: every stage
    // uses the per-factorization relative policy instead.
    let reference = match options.allocation {
        BudgetAllocation::Volume => {
            let (_, total_volume, reference_norm_squared) =
                patch_stats_and_totals(&partitioned, false)?;
            Some((total_volume, reference_norm_squared))
        }
        BudgetAllocation::Norm => None,
    };

    // Project-first: the patches carried between iterations stay exact. The
    // budget-truncated form of a patch is only a split-decision probe; the
    // children of a split are projections of the exact patch. Truncation is
    // therefore applied once, to the final leaves.
    // On the plain path (`sink` is `None`), `nodes` stays `None` and `working`
    // and `next` remain plain `Vec<SubDomainTreeTN<V>>` with no extra vectors.
    let (mut working, mut nodes): (Vec<SubDomainTreeTN<V>>, Option<Vec<usize>>) =
        if let Some(sink) = sink.as_deref_mut() {
            let mut ordered: Vec<_> = partitioned.into_iter().map(|(_, s)| s).collect();
            ordered.sort_by(|left, right| left.patch_order_key().cmp(right.patch_order_key()));
            let roots = ordered.iter().map(|_| sink.split_tree.add_root()).collect();
            (ordered, Some(roots))
        } else {
            (partitioned.into_iter().map(|(_, s)| s).collect(), None)
        };

    loop {
        if let Some((total_volume, reference_norm_squared)) = reference {
            working = assign_volume_budgets(
                working,
                options.cutoff,
                reference_norm_squared,
                total_volume,
            )?;
        }

        let mut next = Vec::new();
        let mut next_nodes = nodes.as_ref().map(|_| Vec::new());
        let mut split_any = false;
        let reporting = sink.is_some();
        let mut node_iter = nodes.into_iter().flatten();
        for subdomain in working {
            let node = node_iter.next();
            // A patch at or below its budget has no probe: it is never split
            // and stays in the result set, so the closing truncation still
            // derives every other leaf's budget from the whole input weight and
            // drops the patch itself.
            let probe = split_decision_probe(&subdomain, center, options)?;
            let over_cap = probe.as_ref().is_some_and(|probe| {
                options
                    .max_bond_dim
                    .is_some_and(|cap| probe.max_bond_dim() > cap)
            });
            let index = match probe {
                Some(probe) if over_cap => choose_split_index(&probe, center, options)?,
                _ => None,
            };
            let Some(index) = index else {
                next.push(subdomain);
                if let (Some(next_nodes), Some(id)) = (next_nodes.as_mut(), node) {
                    next_nodes.push(id);
                }
                continue;
            };

            split_any = true;
            for value in 0..index.dim {
                if let Some((child, split_report)) =
                    project_if_present_reporting(&subdomain, &index, value, center, reporting)?
                {
                    if let (Some(sink), Some(next_nodes), Some(parent)) =
                        (sink.as_deref_mut(), next_nodes.as_mut(), node)
                    {
                        let (error, input_norm) = split_report.map_or((0.0, None), |report| {
                            (report.error_bound().total, report.input_norm)
                        });
                        next_nodes.push(sink.split_tree.add_child(parent, error, input_norm));
                    }
                    next.push(child);
                }
            }
        }

        if !split_any {
            if let (Some(sink), Some(leaf_nodes)) = (sink.as_deref_mut(), next_nodes) {
                for (subdomain, id) in next.iter().zip(leaf_nodes) {
                    sink.split_tree.set_leaf(id, subdomain.projector().clone());
                }
            }
            let partitioned = PartitionedTreeTN::from_subdomains(next)?;
            let truncated = truncate_adaptive_reporting(
                &partitioned,
                center,
                options.cutoff,
                options.allocation,
                options.max_bond_dim,
                sink.as_deref_mut(),
            )?;
            return Ok(truncated);
        }
        working = next;
        nodes = next_nodes;
    }
}

/// Contract two partitions and adaptively truncate the output.
///
/// Contraction uses the already eager-masked patches and the supplied TreeTN
/// contraction options. Compatible pairs are grouped by predicted output
/// projector before numerical work, in logical left-then-right patch order.
/// Unequal overlapping output keys are refined onto the disjoint cells of
/// their common refinement before any masking or contraction, subject to
/// [`crate::AUTOMATIC_REFINEMENT_LIMIT`]. Operand restrictions are masked
/// exactly and cached per original patch; contributions retain pair order.
/// With a cap and [`PatchSplitStrategy::Sequential`], a group stops at its
/// first saturated contribution and retries projected original operands when
/// a split candidate exists. An explicit patch order permits the first pair
/// to use the TreeTN outcome hook; an empty order completes the first pair
/// to preserve its actual node/site order. Chain, Fit and randomized contractions
/// complete each attempted pair, but later pairs can still be skipped.
/// [`PatchSplitStrategy::ExactParameterGain`], an absent cap or an exhausted
/// split order needs all contributions. A completed group's exact sum is
/// truncated once, and the output is then retruncated with budgets computed
/// from the corrected output norm. Saturation is a refinement heuristic,
/// not an error certificate or a proof that the sum has the same rank.
///
/// # Global operators
///
/// A group holds every pair with one output projector, and its exact sum has
/// the sum of the contributions' bonds. An operator that mixes every value of
/// the indices the patches fix, such as a Fourier transform applied to patches
/// of the transformed variable, leaves no constraint on the output: every pair
/// lands in one group, and splitting on an output index does not reduce it.
/// That sum is checked against [`PatchingOptions::group_sum_limit_bytes`]
/// before it is formed. Apply such an operator with
/// [`schedule_merge_refine`](crate::reconstruction::schedule_merge_refine), or
/// the patched Fourier transform of `tensor4all-quanticstransform` built on
/// it, which never forms this sum.
///
/// # Arguments
///
/// * `left` - First validated partition.
/// * `right` - Second validated partition.
/// * `center` - Existing node used by contraction and adaptive truncation.
/// * `contract_options` - Non-dense TreeTN contraction method and rank policy.
/// * `patching_options` - Output discarded-weight budget and its allocation,
///   bond cap, and split options (`patch_order` candidates, `split_strategy`).
///
/// # Returns
///
/// A new partition containing compatible pairwise contractions and their
/// truncated output patches. The whole-network error is best effort and is not
/// bounded by `patching_options.cutoff`.
///
/// An output patch that the cap truncated is not visible in this return value.
/// [`contract_adaptive_with_report`] runs the same computation and reports
/// which patches the cap truncated ([`PatchCapRecord`]).
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for invalid contraction
/// or patching options or a forbidden contraction method,
/// [`PartitionedTreeTNError::TopologyMismatch`] or
/// [`PartitionedTreeTNError::SiteIndexMismatch`] for incompatible patches,
/// [`PartitionedTreeTNError::DTypeMismatch`] for mixed dtypes,
/// [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
/// [`PartitionedTreeTNError::OverlappingProjectors`] for invalid operand layouts,
/// [`PartitionedTreeTNError::RefinementTooLarge`] when the overlapping outputs'
/// common refinement exceeds [`crate::AUTOMATIC_REFINEMENT_LIMIT`],
/// [`PartitionedTreeTNError::GroupSumLimit`] when one group's exact sum would
/// exceed `patching_options.group_sum_limit_bytes`, and
/// [`PartitionedTreeTNError::TreeTN`],
/// [`PartitionedTreeTNError::VolumeOverflow`], or
/// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] from contraction or
/// output truncation. A Fit that fails its residual check is a
/// [`PartitionedTreeTNError::TreeTN`] with a
/// `TreeTNOperationError::FitResidualCheckFailed` source. Errors in skipped
/// numerical work are not evaluated.
/// Neither input is mutated.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     contract_adaptive, PatchingOptions, PartitionedTreeTN, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
///
/// let site = DynIndex::new_dyn(2);
/// let make = |values| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![site.clone()], values)?;
///     Ok(SubDomainTreeTN::from_treetn(TreeTN::from_tensors(
///         vec![tensor],
///         vec![0usize],
///     )?)?)
/// };
/// let left = PartitionedTreeTN::from_subdomain(make(vec![1.0_f64, 2.0])?)?;
/// let right = PartitionedTreeTN::from_subdomain(make(vec![3.0_f64, 4.0])?)?;
/// let result = contract_adaptive(
///     &left,
///     &right,
///     &0,
///     &ContractionOptions::default(),
///     &PatchingOptions {
///         cutoff: 0.0,
///         max_bond_dim: Some(1),
///         ..PatchingOptions::default()
///     },
/// )?;
/// assert_eq!(result.len(), 1);
/// assert!(result.values().next().ok_or("missing result")?.all_indices().is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_adaptive<V>(
    left: &PartitionedTreeTN<V>,
    right: &PartitionedTreeTN<V>,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    contract_adaptive_with_selection(
        left,
        right,
        center,
        contract_options,
        patching_options,
        None,
        None,
    )
}

/// Contract two partitions and adaptively truncate the output, reporting what
/// the bond cap truncated.
///
/// The computation, the arguments, the errors and the returned partition are
/// exactly those of [`contract_adaptive`]. This variant additionally returns a
/// [`PatchingReport`] with one [`PatchCapRecord`] per returned output patch, so
/// a caller can tell a patch that `patching_options.max_bond_dim` truncated
/// from one whose exact rank equals the cap. A patch is reported as
/// cap-truncated when the same cutoff applied without the cap retains a larger
/// bond dimension while one of the returned patch's bonds sits exactly at the
/// cap; a patch whose exact rank equals the cap is not reported.
///
/// Each [`PatchCapRecord`] also carries the Frobenius norm bound discarded by
/// the post-sum group truncation (when formed from a group sum) and the closing
/// truncation, with the share forced by the bond cap. Dropped patches appear in
/// [`PatchingReport::dropped_patches`] with their whole norm and zero cap
/// share. The report does **not** include error from the pairwise contractions
/// (`contract_options.method`, such as zip-up truncation, variational fit
/// approximation, or randomized sketch error) or from operand projection
/// compression when a group splits, so [`PatchingReport::error_bound`] is not a
/// bound on the total error against the exact contraction when those stages
/// approximate.
///
/// Recording costs one extra truncation of each patch that keeps a bond
/// exactly at the cap; the discarded-norm numbers come from the sweeps' own
/// singular values and add no factorization. The plain function pays nothing.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
///
/// Returns the errors of [`contract_adaptive`]; the report adds none.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     contract_adaptive_with_report, PatchingOptions, PartitionedTreeTN, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
///
/// let site = DynIndex::new_dyn(2);
/// let make = |values| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![site.clone()], values)?;
///     Ok(SubDomainTreeTN::from_treetn(TreeTN::from_tensors(
///         vec![tensor],
///         vec![0usize],
///     )?)?)
/// };
/// let left = PartitionedTreeTN::from_subdomain(make(vec![1.0_f64, 2.0])?)?;
/// let right = PartitionedTreeTN::from_subdomain(make(vec![3.0_f64, 4.0])?)?;
/// let (result, report) = contract_adaptive_with_report(
///     &left,
///     &right,
///     &0,
///     &ContractionOptions::default(),
///     &PatchingOptions {
///         cutoff: 0.0,
///         max_bond_dim: Some(1),
///         ..PatchingOptions::default()
///     },
/// )?;
/// // The contraction is a scalar patch: it has no bond for the cap to set.
/// assert_eq!(result.len(), 1);
/// assert_eq!(report.patches.len(), 1);
/// assert!(report.patches[0].bond_dims.is_empty());
/// assert!(!report.patches[0].cap_truncated);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_adaptive_with_report<V>(
    left: &PartitionedTreeTN<V>,
    right: &PartitionedTreeTN<V>,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
) -> Result<(PartitionedTreeTN<V>, PatchingReport)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut sink = ReportSink::default();
    let truncated = contract_adaptive_with_selection(
        left,
        right,
        center,
        contract_options,
        patching_options,
        None,
        Some(&mut sink),
    )?;
    Ok((truncated, sink.finish_contract()))
}

/// Contract two partitions and adaptively truncate the output, forming only
/// the outputs whose projector is in `wanted`.
///
/// This is [`contract_adaptive`] restricted to a selection, as
/// [`PartitionedTreeTN::contract_selected`] restricts
/// [`PartitionedTreeTN::contract`]. A patch pair whose output projector is not
/// in `wanted` is skipped and never contracted. A selected output group is
/// split as in [`contract_adaptive`], so each returned patch has a wanted
/// projector or, after overlap resolution or a split, a refinement of one
/// ([`Projector::is_subset_of`] a wanted key).
/// Selection compares the original pair output keys before refinement. An
/// unselected group's contributions stay excluded even where its region
/// overlaps a selected key. Only selected keys enter the refinement limit;
/// selecting all original keys gives the ordinary adaptive operation.
///
/// # Budget rule
///
/// The adaptive truncation budget is taken over the selected output only.
/// Under [`BudgetAllocation::Volume`], `||F||²` and the total volume in
/// `cutoff * ||F||² * volume_p / total_volume` are the totals of the selected
/// patches. A wanted block can therefore be truncated, or dropped, differently
/// from the same block in a [`contract_adaptive`] call over all outputs, and
/// differently from a call that selects it together with other blocks.
/// [`BudgetAllocation::Norm`] uses a per-patch relative policy and has no
/// totals, so its budgets do not depend on the selection.
///
/// # Arguments
///
/// * `left` - First validated partition.
/// * `right` - Second validated partition.
/// * `center` - Existing node used by contraction and adaptive truncation.
/// * `contract_options` - Non-dense TreeTN contraction method and rank policy.
/// * `patching_options` - Output discarded-weight budget and its allocation,
///   bond cap, and split options.
/// * `wanted` - Exact output projector keys, compared by equality with the
///   pre-split output key of each pair. Duplicates are ignored. A key that no
///   pair produces has no output; an empty slice returns an empty partition.
///   A pair whose key overlaps a wanted key without being equal to it is not
///   formed, so a wanted region holds only the pairs whose key equals it.
///
/// # Returns
///
/// A new partition containing the retained, truncated patches of the selected
/// outputs. The whole-network error is best effort and is not bounded by
/// `patching_options.cutoff`.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
///
/// Returns the errors of [`contract_adaptive`]:
/// [`PartitionedTreeTNError::InvalidOptions`] for invalid contraction or
/// patching options or a forbidden contraction method,
/// [`PartitionedTreeTNError::TopologyMismatch`] or
/// [`PartitionedTreeTNError::SiteIndexMismatch`] for incompatible patches,
/// [`PartitionedTreeTNError::DTypeMismatch`] for mixed dtypes,
/// [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
/// [`PartitionedTreeTNError::OverlappingProjectors`] for invalid operand layouts,
/// [`PartitionedTreeTNError::RefinementTooLarge`] when the selected overlapping
/// outputs' common refinement exceeds [`crate::AUTOMATIC_REFINEMENT_LIMIT`], and
/// [`PartitionedTreeTNError::TreeTN`],
/// [`PartitionedTreeTNError::VolumeOverflow`], or
/// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] from contraction or
/// output truncation. The operand checks run even when no pair is selected.
/// Errors in skipped numerical work are not evaluated. Neither input is mutated.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     contract_adaptive_selected, PatchingOptions, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
///
/// // Row sums of the column-major matrix [[1, 3], [2, 4]] over (x, k).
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
/// let row0 = Projector::from_pairs([(x, 0)])?;
/// let result = contract_adaptive_selected(
///     &rows,
///     &ones,
///     &0,
///     &ContractionOptions::default(),
///     &PatchingOptions {
///         cutoff: 0.0,
///         ..PatchingOptions::default()
///     },
///     &[row0.clone()],
/// )?;
/// assert_eq!(result.len(), 1);
/// let patch = result.get(&row0).ok_or("missing row 0")?;
/// assert_eq!(patch.data().to_dense()?.to_vec::<f64>()?, vec![4.0, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_adaptive_selected<V>(
    left: &PartitionedTreeTN<V>,
    right: &PartitionedTreeTN<V>,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
    wanted: &[Projector],
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
    contract_adaptive_with_selection(
        left,
        right,
        center,
        contract_options,
        patching_options,
        Some(&wanted),
        None,
    )
}

fn contract_adaptive_with_selection<V>(
    left: &PartitionedTreeTN<V>,
    right: &PartitionedTreeTN<V>,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
    wanted: Option<&FxHashSet<Projector>>,
    mut sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Reject invalid contraction options before the empty-operand shortcut so
    // a bad policy or `max_bond_dim == 0` cannot pass through a no-op path.
    validate_contraction_options(contract_options)?;
    validate_patching_options(patching_options)?;
    crate::partitioned_tree_tn::ensure_no_derived_regions(left.derived_regions())?;
    crate::partitioned_tree_tn::ensure_no_derived_regions(right.derived_regions())?;

    let groups = contraction_plan::plan_groups(
        left,
        right,
        center,
        wanted,
        crate::AUTOMATIC_REFINEMENT_LIMIT,
    )?;
    let mut subdomains = Vec::new();
    for pairs in groups {
        subdomains.extend(contract_group_project_first(
            pairs,
            center,
            contract_options,
            patching_options,
            sink.as_deref_mut().map(|sink| &mut sink.group_truncations),
        )?);
    }
    let contracted = PartitionedTreeTN::from_subdomains(subdomains)?;
    let truncated = truncate_adaptive_reporting(
        &contracted,
        center,
        patching_options.cutoff,
        patching_options.allocation,
        patching_options.max_bond_dim,
        sink,
    )?;
    Ok(truncated)
}

fn contract_group_project_first<V>(
    pairs: Vec<(SubDomainTreeTN<V>, SubDomainTreeTN<V>)>,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
    mut group_truncations: Option<&mut FxHashMap<Projector, (DiscardedNorm, Option<f64>)>>,
) -> Result<Vec<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let sequential = patching_options.split_strategy == PatchSplitStrategy::Sequential
        && patching_options.max_bond_dim.is_some();
    let threshold = patching_options
        .max_bond_dim
        .and_then(std::num::NonZeroUsize::new);
    // An explicit order depends only on the common output site space and
    // projector. An implicit order uses the first completed contribution's
    // actual site layout, preserving method-specific axis order and pruning.
    let mut split_index = if sequential && !patching_options.patch_order.is_empty() {
        if let Some((left, right)) = pairs.first() {
            let output = contraction_output_site_indices(left.data(), right.data())?;
            let projector = left
                .projector()
                .intersection(right.projector())
                .ok_or(PartitionedTreeTNError::ProjectorConflict)?;
            patching_options
                .patch_order
                .iter()
                .find(|index| output.contains(index) && !projector.is_projected_at(index))
                .cloned()
        } else {
            None
        }
    } else {
        None
    };

    #[cfg(test)]
    let group_id = GROUP_PAIR_PROBES.with(|probes| {
        let mut probes = probes.borrow_mut();
        let id = probes.len();
        probes.push((pairs.len(), 0, 0));
        id
    });
    let mut contributions = Vec::with_capacity(pairs.len());
    for (left, right) in &pairs {
        #[cfg(test)]
        GROUP_PAIR_PROBES.with(|probes| probes.borrow_mut()[group_id].1 += 1);
        #[cfg(test)]
        crate::partitioned_tree_tn::CONTRACTED_PAIRS.with(|count| count.set(count.get() + 1));
        let contribution = if let Some((index, threshold)) = split_index.as_ref().zip(threshold) {
            #[cfg(test)]
            GROUP_PAIR_PROBES.with(|probes| probes.borrow_mut()[group_id].2 += 1);
            match left.contract_with_outcome(right, center, contract_options.clone(), threshold)? {
                Some(SubDomainContractionOutcome::Saturated) => {
                    return split_group_project_first(
                        &pairs,
                        index,
                        center,
                        contract_options,
                        patching_options,
                        group_truncations,
                    );
                }
                Some(SubDomainContractionOutcome::Completed(contribution)) => Some(contribution),
                None => None,
            }
        } else {
            left.contract(right, center, contract_options.clone())?
        };
        let Some(contribution) = contribution else {
            continue;
        };
        if sequential {
            if contributions.is_empty() && patching_options.patch_order.is_empty() {
                split_index = choose_split_index(&contribution, center, patching_options)?;
            }
            // Bondless contributions have max_bond_dim() == 1 although the
            // TreeTN outcome completes with an empty report. Keep the old rule.
            if patching_options
                .max_bond_dim
                .is_some_and(|cap| contribution.max_bond_dim() >= cap)
            {
                if let Some(index) = &split_index {
                    return split_group_project_first(
                        &pairs,
                        index,
                        center,
                        contract_options,
                        patching_options,
                        group_truncations,
                    );
                }
            }
        }
        contributions.push(contribution);
    }
    if contributions.is_empty() {
        return Ok(Vec::new());
    }
    // Exact-add the whole group without intermediate truncation (strict TreeTN
    // addition), then truncate the completed group exactly once. Repeated
    // add-and-truncate was hash-order dependent and re-approximated the sum at
    // every contribution; the single post-add truncation caps the group once.
    // The sum is refused before it is formed when it would exceed the limit:
    // a global operator puts every pair in this one group.
    let terms: Vec<_> = contributions.iter().collect();
    let mut probe = SubDomainTreeTN::exact_sum_within(
        &terms,
        patching_options.sum_engine,
        patching_options.group_sum_limit_bytes,
        "contract_adaptive",
    )?;
    let truncation = truncation_options_from_contract(contract_options);
    let group_report = if group_truncations.is_some() {
        Some(probe.truncate_with_report(center, truncation)?)
    } else {
        probe.truncate(center, truncation)?;
        None
    };

    let record_group = |map: &mut FxHashMap<Projector, (DiscardedNorm, Option<f64>)>,
                        probe: &SubDomainTreeTN<V>,
                        report: Option<TruncationReport<V>>| {
        if let Some(report) = report {
            map.insert(
                probe.projector().clone(),
                (report.error_bound(), report.input_norm),
            );
        }
    };

    let Some(cap) = patching_options.max_bond_dim else {
        if let Some(map) = group_truncations.as_deref_mut() {
            record_group(map, &probe, group_report);
        }
        return Ok(vec![probe]);
    };
    let saturated = probe.max_bond_dim() >= cap
        || contributions
            .iter()
            .any(|contribution| contribution.max_bond_dim() >= cap);
    if !saturated {
        if let Some(map) = group_truncations.as_deref_mut() {
            record_group(map, &probe, group_report);
        }
        return Ok(vec![probe]);
    }
    let probe = with_split_budget(probe, patching_options.cutoff, patching_options.allocation)?;
    let Some(index) = choose_split_index(&probe, center, patching_options)? else {
        if let Some(map) = group_truncations.as_deref_mut() {
            record_group(map, &probe, group_report);
        }
        return Ok(vec![probe]);
    };
    #[cfg(test)]
    DISCARDED_GROUP_PROBES.with(|count| count.set(count.get() + 1));
    split_group_project_first(
        &pairs,
        &index,
        center,
        contract_options,
        patching_options,
        group_truncations,
    )
}

/// Attach the inherited per-patch budget a split decision needs, if the
/// allocation has one.
///
/// [`BudgetAllocation::Volume`] derives the absolute budget of a single
/// standalone patch (`cutoff * ||F_p||^2`); [`BudgetAllocation::Norm`] needs no
/// absolute budget because split decisions use the relative policy directly, so
/// any inherited absolute budget is left untouched and unused.
fn with_split_budget<V>(
    subdomain: SubDomainTreeTN<V>,
    cutoff: f64,
    allocation: BudgetAllocation,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    match allocation {
        BudgetAllocation::Volume => {
            let reference_norm_squared = subdomain.norm_squared()?;
            let total_volume = subdomain_volume(&subdomain)?;
            assign_volume_budgets(
                vec![subdomain],
                cutoff,
                reference_norm_squared,
                total_volume,
            )?
            .pop()
            .ok_or(PartitionedTreeTNError::Empty)
        }
        BudgetAllocation::Norm => Ok(subdomain),
    }
}

#[cfg(test)]
thread_local! {
    /// Per group of `contract_group_project_first`: (available pairs,
    /// attempted pairs, outcome calls).
    static GROUP_PAIR_PROBES: std::cell::RefCell<Vec<(usize, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Exact group sums built by `contract_group_project_first` and then
    /// discarded because the group was split.
    static DISCARDED_GROUP_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Split a saturated contraction group at `index`: project the original
/// operands of every pair to each coordinate and retry each child group.
fn split_group_project_first<V>(
    pairs: &[(SubDomainTreeTN<V>, SubDomainTreeTN<V>)],
    index: &tensor4all_core::DynIndex,
    center: &V,
    contract_options: &ContractionOptions,
    patching_options: &PatchingOptions,
    mut group_truncations: Option<&mut FxHashMap<Projector, (DiscardedNorm, Option<f64>)>>,
) -> Result<Vec<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut children = Vec::with_capacity(index.dim);
    for value in 0..index.dim {
        let mut child_pairs = Vec::with_capacity(pairs.len());
        let mut projected_left = FxHashMap::default();
        let mut projected_right = FxHashMap::default();
        for (left, right) in pairs {
            let left_key = left.projector().clone();
            if !projected_left.contains_key(&left_key) {
                projected_left.insert(
                    left_key.clone(),
                    project_if_present(left, index, value, center)?,
                );
            }
            let right_key = right.projector().clone();
            if !projected_right.contains_key(&right_key) {
                projected_right.insert(
                    right_key.clone(),
                    project_if_present(right, index, value, center)?,
                );
            }
            if let (Some(child_left), Some(child_right)) = (
                projected_left.get(&left_key).cloned().flatten(),
                projected_right.get(&right_key).cloned().flatten(),
            ) {
                child_pairs.push((child_left, child_right));
            }
        }
        children.extend(contract_group_project_first(
            child_pairs,
            center,
            contract_options,
            patching_options,
            group_truncations.as_deref_mut(),
        )?);
    }
    Ok(children)
}

fn project_if_present<V>(
    subdomain: &SubDomainTreeTN<V>,
    index: &tensor4all_core::DynIndex,
    value: usize,
    center: &V,
) -> Result<Option<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    Ok(project_if_present_reporting(subdomain, index, value, center, false)?.map(|(p, _)| p))
}

type ProjectedSubdomain<V> = (SubDomainTreeTN<V>, Option<TruncationReport<V>>);

fn project_if_present_reporting<V>(
    subdomain: &SubDomainTreeTN<V>,
    index: &tensor4all_core::DynIndex,
    value: usize,
    center: &V,
    reporting: bool,
) -> Result<Option<ProjectedSubdomain<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if !subdomain
        .all_indices()
        .iter()
        .any(|candidate| candidate == index)
    {
        return Ok(Some((subdomain.clone(), None)));
    }
    let Some(mut projected) =
        subdomain.project(&Projector::from_pairs([(index.clone(), value)])?)?
    else {
        return Ok(None);
    };
    let threshold = 64.0
        * projected
            .scalar_kind()?
            .map_or(f64::EPSILON, ScalarKind::epsilon);
    let options = TruncationOptions::new().with_svd_policy(SvdTruncationPolicy::new(threshold));
    let report = if reporting {
        Some(projected.truncate_with_report(center, options)?)
    } else {
        projected.truncate(center, options)?;
        None
    };
    Ok(Some((projected, report)))
}

fn truncation_options_from_contract(options: &ContractionOptions) -> TruncationOptions {
    let mut truncation = TruncationOptions::default();
    if let Some(policy) = options.svd_policy {
        truncation = truncation.with_svd_policy(policy);
    }
    if let Some(max_bond_dim) = options.max_bond_dim {
        truncation = truncation.with_max_bond_dim(max_bond_dim);
    }
    truncation
}

/// Truncate a partition with the budgets of one [`BudgetAllocation`] rule.
///
/// The reference squared norm `||F||²` and total patch volume are measured
/// once from the eager stored patches. Under [`BudgetAllocation::Volume`] a
/// patch receives the absolute local threshold
/// `local_cutoff_p = cutoff * ||F||² * volume_p / total_volume`; its
/// unprojected site dimensions define `volume`, while projected dimensions
/// contribute one. That whole threshold is applied independently at every
/// local SVD truncation of the patch, and patches whose norm is at most their
/// local cutoff are dropped. Under [`BudgetAllocation::Norm`] every local SVD
/// of a patch instead applies the relative squared tail-sum policy with
/// threshold `cutoff` (the ITensor-style relative cutoff of
/// [`TreeTN::truncate`](tensor4all_treetn::TreeTN::truncate)), and no patch is
/// dropped.
///
/// # Best effort, not a global bound
///
/// `cutoff` bounds the discarded-squared-weight of one local factorization.
/// Reuse of the same local cutoff across several bonds or repeated truncation
/// stages does not provide a global error bound; the final whole-network
/// relative error is best effort and may exceed `cutoff`. Use `max_bond_dim`
/// when a hard retained-rank bound is required.
///
/// # Arguments
///
/// * `partitioned` - Homogeneous partition with eagerly masked patches.
/// * `center` - Existing TreeTN node used for every local truncation.
/// * `cutoff` - Finite non-negative dimensionless discarded-weight cutoff;
///   `cutoff = 0` disables threshold truncation.
/// * `allocation` - Rule that spreads `cutoff` over the patches.
/// * `max_bond_dim` - Optional positive maximum retained bond dimension.
///
/// # Returns
///
/// A new partition with the retained patches. Under
/// [`BudgetAllocation::Volume`] the patches also carry their assigned absolute
/// squared-cutoff metadata; under [`BudgetAllocation::Norm`] they carry none,
/// because their truncation was relative. The input partition is unchanged,
/// including when truncation fails.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partitioned` carries derived regions.
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for invalid tolerance or
/// rank cap, [`PartitionedTreeTNError::InvalidCenter`] for an absent center,
/// [`PartitionedTreeTNError::VolumeOverflow`] when a patch volume exceeds the
/// finite `f64` range, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] for a
/// non-finite norm, volume sum, or budget, and typed TreeTN/backend errors for
/// truncation failures. Stored
/// topology, site assignment, and dtype mismatches are rejected before a patch
/// can be dropped as a shortcut.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive, BudgetAllocation, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let make = |values, coordinate| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![site.clone()], values)?;
///     let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(site.clone(), coordinate)])?,
///     )?)
/// };
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     make(vec![10.0_f64, 1.0e12], 0)?,
///     make(vec![1.0e12, 0.01], 1)?,
/// ])?;
/// // Volume drops the negligible patch because its norm is below the budget.
/// let dropped = truncate_adaptive(
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     Some(2),
/// )?;
/// assert_eq!(dropped.len(), 1);
/// assert!(dropped.contains(&Projector::from_pairs([(site.clone(), 0)])?));
/// // Norm never drops a nonzero patch and keeps both.
/// let kept = truncate_adaptive(
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Norm,
///     Some(2),
/// )?;
/// assert_eq!(kept.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn truncate_adaptive<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    truncate_adaptive_with_budget_sites(partitioned, center, cutoff, allocation, max_bond_dim, None)
}

/// Truncate every patch adaptively, optionally computing [`BudgetAllocation::Volume`]
/// budgets independently per group of patches.
///
/// This is the per-group-budget counterpart of [`truncate_adaptive`]:
///
/// - When `budget_sites` is `None`, behavior is identical to [`truncate_adaptive`]
///   (one global norm and volume reference over the whole partition).
/// - When `budget_sites` is `Some(sites)`, patches are partitioned by their
///   projected coordinates on `sites`, and under [`BudgetAllocation::Volume`] each
///   group computes its own squared norm `||F_g||²` and total volume `V_g`,
///   assigning each patch `p` in group `g` the squared-tail budget
///   `cutoff * ||F_g||² * (V_p / V_g)`. This matches splitting the partition by
///   `sites`, calling [`truncate_adaptive`] on each piece, and joining the results,
///   bit for bit. The same contract as the no-floor bullet on
///   [`UniformMergeRefineOptions::merge_budget_sites`](crate::reconstruction::UniformMergeRefineOptions::merge_budget_sites)
///   holds here: each group's budget comes from the group's own reference and
///   there is no absolute floor against the whole output.
/// - [`BudgetAllocation::Norm`] is per patch already and is unaffected by
///   `budget_sites` (though `budget_sites` is still validated).
/// - Like [`truncate_adaptive`], this entry point reports no per-cap records.
///
/// # Arguments
///
/// * `partitioned` - Partition to truncate.
/// * `center` - Node of the shared topology that each truncated patch's TreeTN
///   is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `allocation` - [`BudgetAllocation::Volume`] or [`BudgetAllocation::Norm`].
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
/// * `budget_sites` - Optional subset of projected sites carried by every patch
///   that defines independent [`BudgetAllocation::Volume`] budget groups. Pass
///   `None` for a single global reference across the whole partition.
///
/// # Errors
///
/// Returns the same errors as [`truncate_adaptive`], plus
/// [`PartitionedTreeTNError::InvalidItemSites`] when `budget_sites` names a site
/// outside the partition's layout or not projected by every patch, or
/// [`PartitionedTreeTNError::SiteIndexMismatch`] when a `budget_sites` index has
/// a dimension different from the partition's site space.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_with_budget_sites, BudgetAllocation, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let outer = DynIndex::new_dyn(2);
/// let inner = DynIndex::new_dyn(2);
/// let make = |values, o, i| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![outer.clone(), inner.clone()], values)?;
///     let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(outer.clone(), o), (inner.clone(), i)])?,
///     )?)
/// };
/// // Group outer=0 has norm ~100; group outer=1 has norm ~1e-3.
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     make(vec![100.0_f64; 4], 0, 0)?,
///     make(vec![100.0_f64; 4], 0, 1)?,
///     make(vec![1e-3_f64; 4], 1, 0)?,
///     make(vec![1e-3_f64; 4], 1, 1)?,
/// ])?;
/// // With budget_sites = Some(&[outer]), group outer=1 is judged against its own norm and kept.
/// let kept = truncate_adaptive_with_budget_sites(
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     None,
///     Some(std::slice::from_ref(&outer)),
/// )?;
/// assert_eq!(kept.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn truncate_adaptive_with_budget_sites<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    budget_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    crate::partitioned_tree_tn::ensure_no_derived_regions(partitioned.derived_regions())?;
    let Some(sites) = budget_sites else {
        return truncate_adaptive_reporting(
            partitioned,
            center,
            cutoff,
            allocation,
            max_bond_dim,
            None,
        );
    };

    validate_adaptive_truncation_options(cutoff, max_bond_dim)?;
    partitioned.validate_contents()?;
    let coverage = partitioned.coverage().map(|cov| cov.to_vec());
    if partitioned.is_empty() {
        return Ok(PartitionedTreeTN::new().with_canonical_coverage(coverage));
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;

    let site_positions = template_site_positions(template.data());
    let keys: Vec<Projector> = partitioned.projectors().cloned().collect();
    let budget_groups = group_patch_keys(&site_positions, keys, Some(sites))?;

    let truncated = match allocation {
        BudgetAllocation::Volume => truncate_adaptive_volume_grouped(
            partitioned,
            budget_groups,
            center,
            cutoff,
            max_bond_dim,
            None,
        )?,
        BudgetAllocation::Norm => {
            truncate_adaptive_norm(partitioned, center, cutoff, max_bond_dim, None)?
        }
    };
    Ok(truncated.with_canonical_coverage(coverage))
}

/// Truncate every patch with volume-proportional budgets against an external reference.
///
/// This is the caller-supplied-reference counterpart of [`truncate_adaptive`] with
/// [`BudgetAllocation::Volume`]. Instead of computing the total squared norm and
/// total volume from `partitioned`, it assigns each patch the squared-tail budget
/// `cutoff * reference_norm_squared * (patch_volume / total_volume)`, where
/// `patch_volume` is the product of the dimensions of the site indices the
/// patch's projector leaves free. Any patch whose squared norm is at or below its
/// budget is dropped; retained patches are truncated with the absolute
/// squared-tail policy and record their `budget_squared`.
///
/// Truncating a partition in disjoint pieces against the whole partition's
/// `(reference_norm_squared, total_volume)` assigns every patch the same budget,
/// retains the same patches, and drops the same patches as a single
/// `truncate_adaptive(..., BudgetAllocation::Volume, ...)` call on the whole
/// partition. A `reference_norm_squared` smaller than the piece's own squared
/// norm is accepted: budgets shrink proportionally and fewer patches are dropped.
///
/// When `partitioned` is empty and `total_volume == 0.0`, this returns an empty
/// partition (preserving coverage metadata). For a non-empty partition,
/// `total_volume` must be at least the sum of the patch volumes in `partitioned`.
///
/// # Arguments
///
/// * `partitioned` - Partition (or disjoint piece of a partition) to truncate.
/// * `center` - Node of the shared topology that each truncated patch's TreeTN
///   is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `reference_norm_squared` - External reference squared norm (finite and
///   positive when `total_volume > 0.0`; finite and non-negative when
///   `total_volume == 0.0`).
/// * `total_volume` - External reference total volume (finite, non-negative,
///   and at least the sum of patch volumes in `partitioned`).
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
///
/// # Returns
///
/// A new [`PartitionedTreeTN`] containing the retained truncated patches (with
/// their assigned `budget_squared` metadata) and the input's coverage metadata.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partitioned` carries
/// derived regions, [`PartitionedTreeTNError::InvalidOptions`] for a negative or
/// non-finite `cutoff`, `max_bond_dim == Some(0)`, a negative or non-finite
/// `total_volume`, a `total_volume` smaller than the sum of patch volumes in
/// `partitioned`, a negative or non-finite `reference_norm_squared`, a zero
/// `reference_norm_squared` with a non-zero `total_volume`, or a zero-dimension
/// site index, [`PartitionedTreeTNError::OverlappingProjectors`],
/// [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`], or
/// [`PartitionedTreeTNError::DTypeMismatch`] when the stored partition is
/// invalid, [`PartitionedTreeTNError::InvalidCenter`] for a center absent from
/// the topology, [`PartitionedTreeTNError::VolumeOverflow`] when a patch volume
/// exceeds the finite `f64` range, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] for a
/// non-finite norm, volume sum, or budget, and typed TreeTN/backend errors for truncation
/// failures.
///
/// # Examples
///
/// Note: `whole.norm_squared()` below requires full coverage and returns an
/// error on a partition with partial coverage.
///
/// ```
/// use std::collections::HashSet;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive, truncate_adaptive_with_reference, BudgetAllocation,
///     PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let make = |values, coordinate| -> Result<_, Box<dyn std::error::Error>> {
///     let tensor = IdxTensor::from_dense(vec![site.clone()], values)?;
///     let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(site.clone(), coordinate)])?,
///     )?)
/// };
/// let p0 = make(vec![10.0_f64, 0.0], 0)?;
/// let p1 = make(vec![0.0, 0.01], 1)?;
/// let whole = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()])?;
/// let expected = truncate_adaptive(&whole, &0, 0.1, BudgetAllocation::Volume, Some(2))?;
///
/// let ref_norm_sq = whole.norm_squared()?;
/// let total_vol = 2.0;
/// let piece0 = PartitionedTreeTN::from_subdomains(vec![p0])?;
/// let piece1 = PartitionedTreeTN::from_subdomains(vec![p1])?;
/// let t0 = truncate_adaptive_with_reference(&piece0, &0, 0.1, ref_norm_sq, total_vol, Some(2))?;
/// let t1 = truncate_adaptive_with_reference(&piece1, &0, 0.1, ref_norm_sq, total_vol, Some(2))?;
///
/// let got_keys: HashSet<_> = t0.projectors().chain(t1.projectors()).cloned().collect();
/// let exp_keys: HashSet<_> = expected.projectors().cloned().collect();
/// assert_eq!(got_keys, exp_keys);
/// assert_eq!(t1.len(), 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn truncate_adaptive_with_reference<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    reference_norm_squared: f64,
    total_volume: f64,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let coverage = match prepare_adaptive_truncation(
        partitioned,
        center,
        cutoff,
        max_bond_dim,
        Some((reference_norm_squared, total_volume)),
    )? {
        TruncationPrep::Empty(empty) => return Ok(empty),
        TruncationPrep::Ready { coverage } => coverage,
    };

    let stats = patch_stats(partitioned, false)?;
    let piece_volume = checked_finite_sum(stats.iter().map(|stat| stat.volume))?;
    if total_volume < piece_volume {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "total_volume must be at least the sum of patch volumes in the partition",
        });
    }

    let truncated = truncate_adaptive_volume_with_stats(
        stats,
        center,
        cutoff,
        reference_norm_squared,
        total_volume,
        max_bond_dim,
        None,
    )?;
    Ok(truncated.with_canonical_coverage(coverage))
}

/// [`truncate_adaptive`] with an optional sink for what the cap truncated.
///
/// `records` is `Some` only for the `_with_report` entry points. For every
/// retained patch whose bond sits exactly at the cap it costs one extra
/// truncation of that patch with the same threshold and no cap, which is what
/// separates a rank the cap set from a rank the cutoff left at the cap. The
/// plain entry point passes `None` and pays nothing.
fn truncate_adaptive_reporting<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_adaptive_truncation_options(cutoff, max_bond_dim)?;
    partitioned.validate_contents()?;
    let coverage = partitioned.coverage().map(|cov| cov.to_vec());
    if partitioned.is_empty() {
        return Ok(PartitionedTreeTN::new()
            .with_canonical_coverage(coverage)
            .with_site_indices_if_none(partitioned.site_indices_opt()));
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;

    let truncated = match allocation {
        BudgetAllocation::Volume => {
            truncate_adaptive_volume(partitioned, center, cutoff, max_bond_dim, sink)?
        }
        BudgetAllocation::Norm => {
            truncate_adaptive_norm(partitioned, center, cutoff, max_bond_dim, sink)?
        }
    };
    Ok(truncated
        .with_canonical_coverage(coverage)
        .with_site_indices_if_none(partitioned.site_indices_opt()))
}

/// Compute per-patch Volume-allocated squared-tail budgets for one group of
/// `(volume, norm_squared)` pairs.
///
/// Returns `None` for patches dropped by the group budget
/// (`norm_squared <= local_cutoff_squared`) and `Some(local_cutoff_squared)`
/// for retained patches.
pub(crate) fn volume_group_budgets(items: &[(f64, f64)], cutoff: f64) -> Result<Vec<Option<f64>>> {
    let group_volume = checked_finite_sum(items.iter().map(|&(volume, _)| volume))?;
    if group_volume == 0.0 {
        return Ok(vec![None; items.len()]);
    }
    let group_norm_squared = checked_finite_sum(items.iter().map(|&(_, ns)| ns))?;
    let group_cutoff_squared = cutoff * group_norm_squared;
    if !group_cutoff_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }
    items
        .iter()
        .map(|&(volume, norm_squared)| {
            let local_cutoff_squared = group_cutoff_squared * (volume / group_volume);
            if !local_cutoff_squared.is_finite() {
                return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
            }
            if norm_squared <= local_cutoff_squared {
                Ok(None)
            } else {
                Ok(Some(local_cutoff_squared))
            }
        })
        .collect()
}

/// Volume allocation with per-group `(total_norm_squared, total_volume)` budgets.
fn truncate_adaptive_volume_grouped<V>(
    partitioned: &PartitionedTreeTN<V>,
    budget_groups: Vec<Vec<Projector>>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
    mut sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut retained = Vec::with_capacity(partitioned.len());
    for group_keys in budget_groups {
        let mut stats = Vec::with_capacity(group_keys.len());
        for projector in group_keys {
            let Some(subdomain) = partitioned.get(&projector) else {
                continue;
            };
            let volume = subdomain_volume(subdomain)?;
            let (norm_squared, norm) = norm_and_squared(subdomain, sink.is_some())?;
            stats.push(PatchStats {
                subdomain: subdomain.clone(),
                volume,
                norm_squared,
                norm,
            });
        }
        let group_items: Vec<(f64, f64)> = stats
            .iter()
            .map(|stat| (stat.volume, stat.norm_squared))
            .collect();
        let budgets = volume_group_budgets(&group_items, cutoff)?;

        for (stat, budget) in stats.into_iter().zip(budgets) {
            let Some(local_cutoff_squared) = budget else {
                if let Some(sink) = sink.as_deref_mut() {
                    let norm = stat.norm.unwrap_or_else(|| stat.norm_squared.sqrt());
                    sink.dropped
                        .push(record_dropped_patch(&stat.subdomain, norm));
                }
                continue;
            };
            let subdomain = truncate_patch_and_record(
                stat.subdomain,
                center,
                PatchThreshold::AbsoluteSquared(local_cutoff_squared),
                max_bond_dim,
                stat.norm_squared,
                stat.norm,
                sink.as_deref_mut(),
            )?;
            retained.push(subdomain.with_budget_squared(local_cutoff_squared)?);
        }
    }
    PartitionedTreeTN::from_subdomains(retained)
}

/// Volume allocation: absolute, volume-proportional squared-tail budgets.
fn truncate_adaptive_volume<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
    sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (stats, total_volume, total_norm_squared) =
        patch_stats_and_totals(partitioned, sink.is_some())?;
    truncate_adaptive_volume_with_stats(
        stats,
        center,
        cutoff,
        total_norm_squared,
        total_volume,
        max_bond_dim,
        sink,
    )
}

fn truncate_adaptive_volume_with_stats<V>(
    stats: Vec<PatchStats<V>>,
    center: &V,
    cutoff: f64,
    reference_norm_squared: f64,
    total_volume: f64,
    max_bond_dim: Option<usize>,
    mut sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if total_volume == 0.0 {
        return Ok(PartitionedTreeTN::new());
    }

    let global_cutoff_squared = cutoff * reference_norm_squared;
    if !global_cutoff_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }

    let mut retained = Vec::with_capacity(stats.len());
    for stat in stats {
        let local_cutoff_squared = global_cutoff_squared * (stat.volume / total_volume);
        if !local_cutoff_squared.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }
        if stat.norm_squared <= local_cutoff_squared {
            if let Some(sink) = sink.as_deref_mut() {
                let norm = stat.norm.unwrap_or_else(|| stat.norm_squared.sqrt());
                sink.dropped
                    .push(record_dropped_patch(&stat.subdomain, norm));
            }
            continue;
        }

        let subdomain = truncate_patch_and_record(
            stat.subdomain,
            center,
            PatchThreshold::AbsoluteSquared(local_cutoff_squared),
            max_bond_dim,
            stat.norm_squared,
            stat.norm,
            sink.as_deref_mut(),
        )?;
        retained.push(subdomain.with_budget_squared(local_cutoff_squared)?);
    }

    PartitionedTreeTN::from_subdomains(retained)
}

/// Norm allocation: per-patch relative squared tail-sum cutoffs.
///
/// Each patch is truncated with the relative policy, so no patch is dropped
/// and no accumulated absolute budget is read or attached.
fn truncate_adaptive_norm<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
    mut sink: Option<&mut ReportSink<V>>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut retained = Vec::with_capacity(partitioned.len());
    for subdomain in partitioned.values() {
        let subdomain = subdomain.clone();
        let (norm_squared, norm) = norm_and_squared(&subdomain, sink.is_some())?;
        let subdomain = truncate_patch_and_record(
            subdomain,
            center,
            PatchThreshold::RelativeSquared(cutoff),
            max_bond_dim,
            norm_squared,
            norm,
            sink.as_deref_mut(),
        )?;
        retained.push(subdomain.without_budget_squared());
    }

    PartitionedTreeTN::from_subdomains(retained)
}

/// Truncate one patch, and record whether the cap set one of its ranks and the
/// Frobenius norm bound discarded by the sweep.
///
/// Recording costs one further truncation of the same patch, with the same
/// threshold and no cap, and only for a patch that keeps a bond exactly at the
/// cap: a patch below the cap cannot have been capped, and a patch without
/// bonds has nothing to cap. The discarded-norm numbers come from the sweep's
/// own singular values and add no factorization.
fn truncate_patch_and_record<V>(
    subdomain: SubDomainTreeTN<V>,
    center: &V,
    threshold: PatchThreshold,
    max_bond_dim: Option<usize>,
    norm_squared: f64,
    norm: Option<f64>,
    sink: Option<&mut ReportSink<V>>,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let Some(sink) = sink else {
        let mut subdomain = subdomain;
        truncate_subdomain_with_threshold(&mut subdomain, center, threshold, max_bond_dim)?;
        return Ok(subdomain);
    };

    let mut truncated = subdomain.clone();
    let report = truncate_subdomain_with_threshold_with_report(
        &mut truncated,
        center,
        threshold,
        max_bond_dim,
    )?;
    let cap_truncated = match max_bond_dim {
        Some(cap) if truncated.data().link_dims().contains(&cap) => {
            let mut uncapped = subdomain;
            truncate_subdomain_with_threshold(&mut uncapped, center, threshold, None)?;
            uncapped.data().link_dims().iter().any(|&dim| dim > cap)
        }
        _ => false,
    };
    let input_norm = report
        .input_norm
        .or(norm)
        .unwrap_or_else(|| norm_squared.sqrt());
    sink.records.push(record_patch(
        &truncated,
        cap_truncated,
        input_norm,
        report.error_bound(),
    ));
    Ok(truncated)
}

/// Sum input patches that share an equal projector key, then return the list.
///
/// `add_with_patching` is named for addition, so two patches that describe the
/// same projector region (for example two unprojected patches over one site)
/// must be added by strict subdomain addition rather than silently replacing
/// each other through `from_subdomains`' last-write-wins key semantics.
fn combine_equal_key_subdomains<V>(
    subdomains: Vec<SubDomainTreeTN<V>>,
    options: &PatchingOptions,
) -> Result<Vec<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Patches with one key are summed in input order.
    let mut by_key: FxHashMap<Projector, Vec<SubDomainTreeTN<V>>> = FxHashMap::default();
    for subdomain in subdomains {
        by_key
            .entry(subdomain.projector().clone())
            .or_default()
            .push(subdomain);
    }
    // Every group is checked against the limit before any sum is built, in
    // canonical key order, so a `GroupSumLimit` error names the same group on
    // every run.
    let mut groups: Vec<_> = by_key.into_iter().collect();
    groups.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));
    for (_, group) in &groups {
        let terms: Vec<_> = group.iter().collect();
        SubDomainTreeTN::ensure_exact_sum_within(
            &terms,
            options.group_sum_limit_bytes,
            "add_with_patching",
        )?;
    }
    groups
        .into_iter()
        .map(|(_, mut group)| {
            if group.len() == 1 {
                return group.pop().ok_or(PartitionedTreeTNError::Empty);
            }
            let terms: Vec<_> = group.iter().collect();
            SubDomainTreeTN::exact_sum_checked(&terms, options.sum_engine)
        })
        .collect()
}

fn validate_patching_options(options: &PatchingOptions) -> Result<()> {
    validate_adaptive_truncation_options(options.cutoff, options.max_bond_dim)?;
    for (position, index) in options.patch_order.iter().enumerate() {
        if index.dim == 0 {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "patching",
                reason: "patch_order cannot contain zero-dimensional indices",
            });
        }
        if options.patch_order[..position]
            .iter()
            .any(|previous| previous == index)
        {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "patching",
                reason: "patch_order cannot contain duplicate full indices",
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_adaptive_truncation_options(
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> Result<()> {
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "cutoff must be finite and non-negative",
        });
    }
    validate_svd_truncation_options(max_bond_dim, None).map_err(|_| {
        PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "max_bond_dim must be at least 1",
        }
    })?;
    Ok(())
}

pub(crate) enum TruncationPrep<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    Empty(PartitionedTreeTN<V>),
    Ready { coverage: Option<Vec<Projector>> },
}

pub(crate) fn prepare_adaptive_truncation<V>(
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
    reference: Option<(f64, f64)>,
) -> Result<TruncationPrep<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_adaptive_truncation_options(cutoff, max_bond_dim)?;
    if let Some((reference_norm_squared, total_volume)) = reference {
        validate_reference_truncation_options(reference_norm_squared, total_volume)?;
    }
    partitioned.validate_contents()?;
    crate::partitioned_tree_tn::ensure_no_derived_regions(partitioned.derived_regions())?;
    let coverage = partitioned.coverage().map(|cov| cov.to_vec());
    if partitioned.is_empty() {
        return Ok(TruncationPrep::Empty(
            PartitionedTreeTN::new().with_canonical_coverage(coverage),
        ));
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;
    Ok(TruncationPrep::Ready { coverage })
}

pub(crate) fn validate_reference_truncation_options(
    reference_norm_squared: f64,
    total_volume: f64,
) -> Result<()> {
    if !total_volume.is_finite() || total_volume < 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "total_volume must be finite and non-negative",
        });
    }
    if !reference_norm_squared.is_finite() || reference_norm_squared < 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "reference_norm_squared must be finite and non-negative",
        });
    }
    if total_volume > 0.0 && reference_norm_squared <= 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "reference_norm_squared must be positive when total_volume is non-zero",
        });
    }
    Ok(())
}

fn validate_patch_order<V>(subdomain: &SubDomainTreeTN<V>, options: &PatchingOptions) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let indices = subdomain.all_indices();
    for requested in &options.patch_order {
        let Some(matched) = indices.iter().find(|candidate| *candidate == requested) else {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "patching",
                reason: "patch_order must contain only full TreeTN site indices",
            });
        };
        // `DynIndex` equality excludes the dimension, so an identity-matching
        // entry with a different dimension must be rejected before any split
        // uses the aliased dimension for masking or indexing.
        if requested.dim != matched.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
    }
    Ok(())
}

fn assign_volume_budgets<V>(
    subdomains: Vec<SubDomainTreeTN<V>>,
    cutoff: f64,
    reference_norm_squared: f64,
    total_volume: f64,
) -> Result<Vec<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if subdomains.is_empty() {
        return Ok(subdomains);
    }
    if total_volume == 0.0 {
        return Ok(Vec::new());
    }

    let global_cutoff_squared = cutoff * reference_norm_squared;
    if !global_cutoff_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }

    subdomains
        .into_iter()
        .map(|subdomain| {
            let volume = subdomain_volume(&subdomain)?;
            let local_cutoff_squared = global_cutoff_squared * (volume / total_volume);
            if !local_cutoff_squared.is_finite() {
                return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
            }
            subdomain.with_budget_squared(local_cutoff_squared)
        })
        .collect()
}

/// Split-decision probe of one exact patch.
///
/// The probe is the patch with its cutoff budget applied and no bond cap: a
/// capped value could not distinguish an exact rank from a truncated one. It
/// only decides whether and where to split; the patch itself stays exact.
///
/// Under [`BudgetAllocation::Volume`] the patch's assigned absolute budget is
/// used and a patch at or below it returns `None`: it is never split, and the
/// final adaptive truncation drops it. Under [`BudgetAllocation::Norm`] the
/// relative policy is used and every patch is probed.
fn split_decision_probe<V>(
    subdomain: &SubDomainTreeTN<V>,
    center: &V,
    options: &PatchingOptions,
) -> Result<Option<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let threshold = match options.allocation {
        BudgetAllocation::Volume => {
            let budget_squared = inherited_budget_squared(subdomain)?;
            if subdomain.norm_squared()? <= budget_squared {
                return Ok(None);
            }
            PatchThreshold::AbsoluteSquared(budget_squared)
        }
        BudgetAllocation::Norm => PatchThreshold::RelativeSquared(options.cutoff),
    };
    let mut probe = subdomain.clone();
    truncate_subdomain_with_threshold(&mut probe, center, threshold, None)?;
    Ok(Some(probe))
}

/// Inherited absolute budget of one patch under [`BudgetAllocation::Volume`].
///
/// Split decisions need the budget that the enclosing operation assigned, so a
/// missing budget is an internal option error rather than a default.
fn inherited_budget_squared<V>(subdomain: &SubDomainTreeTN<V>) -> Result<f64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    subdomain
        .budget_squared()
        .ok_or(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "adaptive split decisions require assigned patch budgets",
        })
}

/// Compute `(norm_squared, optional_unsquared_norm)` for one patch.
///
/// `SubDomainTreeTN::norm_squared` squares the result of `norm()`, so on the
/// reporting path we call `norm()` once and keep the unsquared value to avoid
/// underflow to `0.0` for tiny dropped or bondless patches.
fn norm_and_squared<V>(
    subdomain: &SubDomainTreeTN<V>,
    reporting: bool,
) -> Result<(f64, Option<f64>)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (norm_squared, norm) = if reporting {
        let norm = subdomain.norm()?;
        (norm * norm, Some(norm))
    } else {
        (subdomain.norm_squared()?, None)
    };
    if !norm_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }
    Ok((norm_squared, norm))
}

fn patch_stats<V>(partitioned: &PartitionedTreeTN<V>, reporting: bool) -> Result<Vec<PatchStats<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut stats = Vec::with_capacity(partitioned.len());
    let mut patches: Vec<_> = partitioned.values().collect();
    sort_by_patch_order(
        &mut patches,
        |left, right| left.patch_order_key().cmp(right.patch_order_key()),
        |patch| patch.content_digest(),
    );
    for subdomain in patches {
        let volume = subdomain_volume(subdomain)?;
        let (norm_squared, norm) = norm_and_squared(subdomain, reporting)?;
        stats.push(PatchStats {
            subdomain: subdomain.clone(),
            volume,
            norm_squared,
            norm,
        });
    }
    Ok(stats)
}

fn patch_stats_and_totals<V>(
    partitioned: &PartitionedTreeTN<V>,
    reporting: bool,
) -> Result<(Vec<PatchStats<V>>, f64, f64)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let stats = patch_stats(partitioned, reporting)?;
    let total_volume = checked_finite_sum(stats.iter().map(|stat| stat.volume))?;
    let total_norm_squared = checked_finite_sum(stats.iter().map(|stat| stat.norm_squared))?;
    Ok((stats, total_volume, total_norm_squared))
}

/// Volume of one patch: the product of the dimensions of the site indices its
/// projector leaves free, computed in `f64`.
///
/// Volumes enter budget ratios `volume_p / total_volume`, volume sums, and
/// reference-volume boundary checks, so a
/// `usize` product would overflow on any patch with more unprojected bits
/// than the word width (64+ binary sites) while every consumer converts to
/// `f64` anyway. Powers of two, the dimensions of binary sites, are exact in
/// `f64`; a product of other dimensions instead accumulates sequential `f64`
/// rounding — up to one unit roundoff (`2^-53`) per factor once the running
/// product exceeds `2^53` — so a budget ratio computed from such a volume
/// can drift a few units in the last place (ULPs) from the exactly rounded
/// product and flip a boundary keep/drop decision. A product beyond the
/// finite `f64` range (roughly 1024 binary sites) is still an error, not a
/// silent infinity.
pub(crate) fn subdomain_volume<V>(subdomain: &SubDomainTreeTN<V>) -> Result<f64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut volume = 1.0_f64;
    for index in subdomain.all_indices() {
        if index.dim == 0 {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "patching",
                reason: "TreeTN site indices must have positive dimensions",
            });
        }
        if !subdomain.projector().is_projected_at(&index) {
            volume *= index.dim as f64;
        }
    }
    if volume.is_finite() {
        Ok(volume)
    } else {
        Err(PartitionedTreeTNError::VolumeOverflow)
    }
}

fn checked_product(
    factors: impl IntoIterator<Item = Result<usize>>,
    overflow: fn() -> PartitionedTreeTNError,
) -> Result<usize> {
    factors.into_iter().try_fold(1usize, |product, factor| {
        product.checked_mul(factor?).ok_or_else(overflow)
    })
}

pub(crate) fn checked_finite_sum(values: impl IntoIterator<Item = f64>) -> Result<f64> {
    values.into_iter().try_fold(0.0, |sum, value| {
        if !value.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }
        let next = sum + value;
        if next.is_finite() {
            Ok(next)
        } else {
            Err(PartitionedTreeTNError::NonFiniteAdaptiveValue)
        }
    })
}

/// Squared discarded-weight threshold applied at each local SVD of a patch.
///
/// `AbsoluteSquared` is the `Volume` allocation's per-patch budget;
/// `RelativeSquared` is the `Norm` allocation's per-factorization relative
/// cutoff. Both use the squared-value measure and the discarded-tail-sum rule.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PatchThreshold {
    /// Drop a suffix while its cumulative squared weight stays below this
    /// absolute threshold.
    AbsoluteSquared(f64),
    /// Drop a suffix while its cumulative squared weight stays below this
    /// fraction of the factorization's own total squared weight.
    RelativeSquared(f64),
}

impl PatchThreshold {
    fn threshold(self) -> f64 {
        match self {
            Self::AbsoluteSquared(threshold) | Self::RelativeSquared(threshold) => threshold,
        }
    }

    fn policy(self) -> SvdTruncationPolicy {
        let policy = SvdTruncationPolicy::new(self.threshold())
            .with_squared_values()
            .with_discarded_tail_sum();
        match self {
            Self::AbsoluteSquared(_) => policy.with_absolute(),
            Self::RelativeSquared(_) => policy.with_relative(),
        }
    }
}

/// Truncate one subdomain with its whole discarded-weight threshold.
///
/// The whole `threshold` is passed to every local SVD of the truncation sweep.
/// Reuse across several bonds or repeated truncation stages is intentional and
/// best effort; it provides no global error bound, so there is no per-edge
/// division and no consumable remaining-budget bookkeeping.
fn truncate_subdomain_with_threshold<V>(
    subdomain: &mut SubDomainTreeTN<V>,
    center: &V,
    threshold: PatchThreshold,
    max_bond_dim: Option<usize>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let options = validated_threshold_options(threshold, max_bond_dim)?;
    subdomain.truncate(center, options)
}

fn truncate_subdomain_with_threshold_with_report<V>(
    subdomain: &mut SubDomainTreeTN<V>,
    center: &V,
    threshold: PatchThreshold,
    max_bond_dim: Option<usize>,
) -> Result<TruncationReport<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let options = validated_threshold_options(threshold, max_bond_dim)?;
    subdomain.truncate_with_report(center, options)
}

fn validated_threshold_options(
    threshold: PatchThreshold,
    max_bond_dim: Option<usize>,
) -> Result<TruncationOptions> {
    let cutoff = threshold.threshold();
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }
    if max_bond_dim == Some(0) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "max_bond_dim must be at least 1",
        });
    }

    // Discarded-tail-sum cutoff on squared singular values: the local
    // factorization drops a suffix while its cumulative squared discarded
    // weight stays below the (absolute or relative) threshold.
    let mut options = TruncationOptions::default().with_svd_policy(threshold.policy());
    if let Some(max_bond_dim) = max_bond_dim {
        options = options.with_max_bond_dim(max_bond_dim);
    }
    Ok(options)
}

fn choose_split_index<V>(
    subdomain: &SubDomainTreeTN<V>,
    center: &V,
    options: &PatchingOptions,
) -> Result<Option<tensor4all_core::DynIndex>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let candidates = split_candidates(subdomain, options);
    if candidates.is_empty() {
        return Ok(None);
    }

    match options.split_strategy {
        PatchSplitStrategy::Sequential => Ok(candidates.into_iter().next()),
        PatchSplitStrategy::ExactParameterGain => {
            choose_exact_parameter_gain_split(subdomain, center, options, candidates)
        }
    }
}

fn split_candidates<V>(
    subdomain: &SubDomainTreeTN<V>,
    options: &PatchingOptions,
) -> Vec<tensor4all_core::DynIndex>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut names = subdomain.data().node_names();
    names.sort();
    let all_indices: Vec<_> = names
        .iter()
        .flat_map(|name| subdomain.data().node_site_indices(name).unwrap_or_default())
        .collect();
    let raw_candidates: Vec<_> = if options.patch_order.is_empty() {
        all_indices.clone()
    } else {
        options.patch_order.clone()
    };

    raw_candidates
        .into_iter()
        .filter(|index| !subdomain.is_projected_at(index))
        .filter(|index| all_indices.iter().any(|candidate| candidate == index))
        .fold(Vec::new(), |mut candidates, index| {
            if !candidates.iter().any(|candidate| candidate == &index) {
                candidates.push(index);
            }
            candidates
        })
}

fn choose_exact_parameter_gain_split<V>(
    subdomain: &SubDomainTreeTN<V>,
    center: &V,
    options: &PatchingOptions,
    candidates: Vec<tensor4all_core::DynIndex>,
) -> Result<Option<tensor4all_core::DynIndex>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut best: Option<(usize, tensor4all_core::DynIndex)> = None;
    for candidate in candidates {
        let candidate_count = split_child_parameter_count(subdomain, center, &candidate, options)?;
        if best
            .as_ref()
            .is_none_or(|(best_count, _)| candidate_count < *best_count)
        {
            best = Some((candidate_count, candidate));
        }
    }
    Ok(best.map(|(_, index)| index))
}

/// Count the logical parameters of the truncated children of one split.
///
/// The truncation of each projected child follows the active allocation:
/// an inherited absolute budget under [`BudgetAllocation::Volume`] (children
/// below it contribute nothing) and the relative policy under
/// [`BudgetAllocation::Norm`] (no child is discarded).
fn split_child_parameter_count<V>(
    subdomain: &SubDomainTreeTN<V>,
    center: &V,
    index: &tensor4all_core::DynIndex,
    options: &PatchingOptions,
) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let children = split_subdomain(subdomain, index, options.allocation)?;
    children.into_iter().try_fold(0usize, |total, mut child| {
        let threshold = match options.allocation {
            BudgetAllocation::Volume => {
                let budget_squared = inherited_budget_squared(&child)?;
                if child.norm_squared()? <= budget_squared {
                    return Ok(total);
                }
                PatchThreshold::AbsoluteSquared(budget_squared)
            }
            BudgetAllocation::Norm => PatchThreshold::RelativeSquared(options.cutoff),
        };
        truncate_subdomain_with_threshold(&mut child, center, threshold, options.max_bond_dim)?;
        let child_count = logical_parameter_count(&child)?;
        total
            .checked_add(child_count)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)
    })
}

pub(crate) fn logical_parameter_count<V>(subdomain: &SubDomainTreeTN<V>) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut total = 0usize;
    for name in subdomain.data().node_names() {
        let node = subdomain
            .data()
            .node_index(&name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let tensor = subdomain
            .data()
            .tensor(node)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let local = checked_product(tensor.dims().into_iter().map(Ok), || {
            PartitionedTreeTNError::LogicalParameterCountOverflow
        })?;
        total = total
            .checked_add(local)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    }
    Ok(total)
}

/// Split one patch along `index` into one child per coordinate.
///
/// Under [`BudgetAllocation::Volume`] each child inherits an equal share of the
/// parent's assigned absolute budget. Under [`BudgetAllocation::Norm`] no
/// absolute budget is inherited or carried: children are truncated with the
/// relative policy when a split decision needs it.
fn split_subdomain<V>(
    subdomain: &SubDomainTreeTN<V>,
    index: &tensor4all_core::DynIndex,
    allocation: BudgetAllocation,
) -> Result<Vec<SubDomainTreeTN<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if index.dim == 0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "cannot split along a zero-dimensional index",
        });
    }

    let child_budget_squared = match allocation {
        BudgetAllocation::Volume => subdomain
            .budget_squared()
            .map(|budget_squared| budget_squared / index.dim as f64),
        BudgetAllocation::Norm => None,
    };
    let mut children = Vec::with_capacity(index.dim);
    for value in 0..index.dim {
        let projector = Projector::from_pairs([(index.clone(), value)])?;
        let child = subdomain
            .project(&projector)?
            .ok_or(PartitionedTreeTNError::ProjectorConflict)?;
        children.push(match child_budget_squared {
            Some(budget_squared) => child.with_budget_squared(budget_squared)?,
            None if allocation == BudgetAllocation::Norm => child.without_budget_squared(),
            None => child,
        });
    }
    Ok(children)
}

/// Test fixture shared by the patching and lanes truncation suites: a chain of
/// `n` binary sites joined by unit bonds, every site carrying the entries
/// `[3.0, 1.0]`.
///
/// One patch that projects `k` of these sites leaves `n - k` unprojected binary
/// sites, so its volume is `2^(n - k)` and its squared norm is a product of
/// per-site `(3.0^2 + 1.0^2)` factors. `n` beyond 63 therefore makes the volume
/// unrepresentable in `usize` while every tensor of the chain stays rank one.
#[cfg(test)]
pub(crate) fn binary_site_chain(
    n: usize,
) -> (
    Vec<DynIndex>,
    tensor4all_treetn::TreeTN<tensor4all_core::IdxTensor, usize>,
) {
    binary_site_chain_with_entries(n, [3.0, 1.0])
}

#[cfg(test)]
pub(crate) fn binary_site_chain_with_entries(
    n: usize,
    entries: [f64; 2],
) -> (
    Vec<DynIndex>,
    tensor4all_treetn::TreeTN<tensor4all_core::IdxTensor, usize>,
) {
    use tensor4all_core::IdxTensor;
    use tensor4all_treetn::TreeTN;

    let sites: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let bonds: Vec<DynIndex> = (0..n.saturating_sub(1))
        .map(|_| DynIndex::new_bond(1).expect("bond dimension 1 is representable"))
        .collect();
    let mut tensors = Vec::with_capacity(n);
    for (position, site) in sites.iter().enumerate() {
        let mut indices = Vec::with_capacity(3);
        if position > 0 {
            indices.push(bonds[position - 1].clone());
        }
        indices.push(site.clone());
        if position + 1 < n {
            indices.push(bonds[position].clone());
        }
        tensors.push(
            IdxTensor::from_dense(indices, entries.to_vec())
                .expect("two entries fit one binary site of unit bonds"),
        );
    }
    let names: Vec<usize> = (0..n).collect();
    let tree = TreeTN::from_tensors(tensors, names).expect("unit bonds join a chain");
    (sites, tree)
}

/// Test fixture shared by the patching and lanes truncation suites: the
/// [`binary_site_chain`] partition of two patches with disjoint projectors.
///
/// Patch `a` projects site 0 to coordinate 0, leaving `n - 1` unprojected
/// sites (volume `2^(n - 1)`, squared norm `9 * 10^(n - 1)`); patch `b`
/// projects sites 0 and 1 to coordinate 1, leaving `n - 2` unprojected sites
/// (volume `2^(n - 2)`, squared norm `10^(n - 2)`). The volumes and squared
/// norms are exact for every `n`, and the volume ratio `a : b` is `2 : 1`.
#[cfg(test)]
pub(crate) fn binary_site_chain_partition(n: usize) -> (Vec<DynIndex>, PartitionedTreeTN<usize>) {
    let (sites, tree) = binary_site_chain(n);
    let a = SubDomainTreeTN::new(
        tree.clone(),
        Projector::from_pairs([(sites[0].clone(), 0)]).expect("site 0 has coordinate 0"),
    )
    .expect("projecting site 0 leaves a chain");
    let b = SubDomainTreeTN::new(
        tree,
        Projector::from_pairs([(sites[0].clone(), 1), (sites[1].clone(), 1)])
            .expect("sites 0 and 1 have coordinate 1"),
    )
    .expect("projecting sites 0 and 1 leaves a chain");
    let partitioned =
        PartitionedTreeTN::from_subdomains(vec![a, b]).expect("the projectors are disjoint");
    (sites, partitioned)
}

/// Test helper for the [`binary_site_chain_partition`] volume-allocation
/// suites: asserts that a truncation of the 70-site partition assigns every
/// patch the budget of the equivalent 6-site partition scaled by `10^64`.
///
/// Both partitions have the same volume ratios and the same per-site entries,
/// so their per-patch budgets may differ only by the squared-norm scale
/// factor `10^(70 - 6)`, whatever entry point assigned them.
#[cfg(test)]
pub(crate) fn assert_binary_chain_budgets_scale(
    big_sites: &[DynIndex],
    big: &PartitionedTreeTN,
    small_sites: &[DynIndex],
    small: &PartitionedTreeTN,
) {
    let big_a =
        Projector::from_pairs([(big_sites[0].clone(), 0)]).expect("site 0 has coordinate 0");
    let big_b = Projector::from_pairs([(big_sites[0].clone(), 1), (big_sites[1].clone(), 1)])
        .expect("sites 0 and 1 have coordinate 1");
    let small_a =
        Projector::from_pairs([(small_sites[0].clone(), 0)]).expect("site 0 has coordinate 0");
    let small_b = Projector::from_pairs([(small_sites[0].clone(), 1), (small_sites[1].clone(), 1)])
        .expect("sites 0 and 1 have coordinate 1");
    for (projector, small_projector) in [(&big_a, &small_a), (&big_b, &small_b)] {
        let big_budget = big
            .get(projector)
            .expect("the big partition retains the patch")
            .budget_squared()
            .expect("volume allocation assigns a budget");
        let small_budget = small
            .get(small_projector)
            .expect("the small partition retains the patch")
            .budget_squared()
            .expect("volume allocation assigns a budget");
        assert!(
            (big_budget - small_budget * 1.0e64).abs() <= 1.0e-9 * big_budget,
            "patch budget {big_budget:e} is not the 6-site budget {small_budget:e} scaled by 1e64"
        );
    }
}

#[cfg(test)]
mod tests;
