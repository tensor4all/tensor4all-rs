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

use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet, HashMap},
    fmt::Debug,
    hash::Hash,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::IdxTensor;
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{LinearOperator, TruncationOptions};

use super::super::engine::{checked_add, MergeExecution};
use super::super::target::{
    apply_subset_term_with_truncation_on_session, PreparedSubsetOperator, SubsetOperatorPlan,
    SubsetTermBinding,
};
use super::super::{finite, invalid, ReconstructionTarget, SubsetOperatorOptions};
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
/// - [`TruncationOptions::default()`] (`svd_policy().is_none() &&
///   max_bond_dim().is_none()`) keeps exact sums without SVD truncation, so
///   [`MergeRefineReport::error_bound`] stays `0.0`.
/// - Setting `.with_svd_policy(...)` and/or `.with_max_bond_dim(...)` on
///   `truncation` bounds both Stage 0 leaf operator application and each
///   butterfly merge towards `center` on the lane's explicit session.
///   [`MergeRefineReport::error_bound`] records only the accumulated
///   butterfly merge-level truncation error `‖sum − truncated‖_F` (combined in
///   L2 across disjoint output regions within each level and summed across
///   levels by the triangle inequality); Stage 0 leaf application truncation is
///   unmeasured, so `error_bound` can be `0.0` at `output_depth = Some(0)` even
///   when Stage 0 truncates.
/// - `contraction.group_sum` (must be [`GroupSum::Exact`](crate::GroupSum::Exact))
///   and `contraction.group_sum_limit_bytes` govern exact sibling summation in
///   each butterfly group. `contraction.contraction` is validated upfront and
///   otherwise unused because Stage 0 uses zip-up application bounded by
///   `truncation` and butterfly merges use `contraction.group_sum` and
///   `truncation`.
/// - `merge_refine.merge_policy` must be [`MergePolicy::Exact`] and
///   `merge_refine.application` must be [`OperatorApplication::Exact`]; any
///   other value is rejected as invalid configuration.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     reconstruction::{
///         CoverageContract, MergePolicy, OperatorApplication, UniformMergeRefineOptions,
///     },
///     GroupSum, SumEngine, DEFAULT_GROUP_SUM_LIMIT_BYTES,
/// };
///
/// let options = UniformMergeRefineOptions::<usize>::default();
/// assert_eq!(options.merge_refine.output_depth, None);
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
/// assert!(options.output_regions_by_spectator.is_none());
/// ```
#[derive(Debug, Clone)]
pub struct UniformMergeRefineOptions<V> {
    /// Scheduler geometry, depth, output-region filter, coverage, and work/term
    /// limits. `merge_policy` must be [`MergePolicy::Exact`] and `application`
    /// must be [`OperatorApplication::Exact`].
    pub merge_refine: MergeRefineOptions<V>,
    /// Group-summation controls (`group_sum` and `group_sum_limit_bytes`).
    /// `group_sum` must be [`GroupSum::Exact`](crate::GroupSum::Exact);
    /// `contraction.contraction` is validated upfront and otherwise unused.
    pub contraction: PartitionedContractionOptions,
    /// SVD truncation applied during Stage 0 leaf operator application and
    /// once at `center` after summing butterfly siblings.
    /// [`TruncationOptions::default()`] means exact application and exact sums
    /// (no SVD truncation).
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
    pub compute_error_bound: bool,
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
    pub output_regions_by_spectator: Option<HashMap<Projector, Vec<OutputRegion>>>,
}

impl<V> Default for UniformMergeRefineOptions<V> {
    fn default() -> Self {
        Self {
            merge_refine: MergeRefineOptions::default(),
            contraction: PartitionedContractionOptions::default(),
            truncation: TruncationOptions::default(),
            compute_error_bound: true,
            output_regions_by_spectator: None,
        }
    }
}

impl<V> UniformMergeRefineOptions<V> {
    fn is_truncating(&self) -> bool {
        self.truncation.svd_policy().is_some() || self.truncation.max_bond_dim().is_some()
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
}

/// Estimate the number of live butterfly work items at each level
/// `1..=output_depth` for a single spectator group under `filter`.
fn estimate_spectator_level_work<'a>(
    geometry: &ScheduleGeometry,
    output_depth: usize,
    filter: &OutputFilter,
    spectator: usize,
    stage0_input_keys: impl IntoIterator<Item = &'a InputKey>,
) -> Vec<usize> {
    let mut per_level = Vec::with_capacity(output_depth);
    let wanted = filter.wanted_for(spectator);
    let mut keys = vec![geometry.root_output(spectator)];
    let mut input_keys: BTreeSet<InputKey> = stage0_input_keys.into_iter().cloned().collect();
    for level_index in 1..=output_depth {
        let active_axes: Vec<usize> = geometry
            .axes
            .iter()
            .enumerate()
            .filter(|(_, axis)| level_index <= axis.outputs.len())
            .map(|(axis_index, _)| axis_index)
            .collect();
        let mut next_keys = Vec::new();
        for key in &keys {
            if let Ok(children) =
                geometry.child_keys(key, &active_axes, wanted, (usize::MAX, "max_work_items"))
            {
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

/// Return how many contiguous spectators from the front of `work_per_spectator`
/// to pack into the next batch (always at least 1 when non-empty).
///
/// Invariant: each added spectator after the first keeps every level's
/// accumulated work `<= 2 * lane_budget.max(1)` (`cap`), and packing stops as
/// soon as every level has reached at least `lane_budget.max(1)` or the next
/// spectator would push any level above `cap`.
fn next_spectator_batch_len(work_per_spectator: &[Vec<usize>], lane_budget: usize) -> usize {
    if work_per_spectator.is_empty() {
        return 0;
    }
    let budget = lane_budget.max(1);
    let cap = budget.saturating_mul(2);
    let mut count = 1usize;
    let mut batch_levels = work_per_spectator[0].clone();
    while count < work_per_spectator.len() && batch_levels.iter().any(|&w| w < budget) {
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

/// Validated metadata shared by serial and lane-parallel uniform butterfly runs.
struct ValidatedUniformPlan<V> {
    geometry: ScheduleGeometry,
    output_depth: usize,
    filter: OutputFilter,
    is_empty: bool,
    resolved_item_sites: Option<Vec<(V, usize, DynIndex)>>,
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

fn validate_uniform_plan<V>(
    preimage: &ReconstructionTarget<V>,
    selection: &[DynIndex],
    options: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
) -> Result<ValidatedUniformPlan<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if options.merge_refine.merge_policy != MergePolicy::Exact {
        return Err(invalid(
            "uniform merge-refine requires MergePolicy::Exact; use schedule_merge_refine for adaptive merge policies",
        ));
    }
    if !matches!(options.merge_refine.application, OperatorApplication::Exact) {
        return Err(invalid(
            "uniform merge-refine requires OperatorApplication::Exact; use schedule_merge_refine for measured or certified operator applications",
        ));
    }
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

    let mut geometry =
        ScheduleGeometry::new(selection, options.merge_refine.coordinate_groups.as_deref())?;
    let levels = geometry.level_count();
    let output_depth = options.merge_refine.output_depth.unwrap_or(levels);
    if output_depth > levels {
        return Err(invalid(
            "output_depth must not exceed the longest coordinate group",
        ));
    }
    enum RawFilter {
        All,
        Uniform(Vec<InputKey>),
        BySpectator(HashMap<Projector, Vec<InputKey>>),
    }
    let raw_filter = match (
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
        (Some(regions), None) => RawFilter::Uniform(
            regions
                .iter()
                .map(|region| geometry.output_prefix(region))
                .collect::<Result<Vec<_>>>()?,
        ),
        (None, Some(map)) => {
            let mut entries: Vec<(&Projector, &Vec<OutputRegion>)> = map.iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));
            let mut validated = HashMap::with_capacity(entries.len());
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
                validated.insert(spectator_proj.clone(), prefixes);
            }
            RawFilter::BySpectator(validated)
        }
        (None, None) => RawFilter::All,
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
    Ok(ValidatedUniformPlan {
        geometry,
        output_depth,
        filter,
        is_empty,
        resolved_item_sites,
    })
}

fn empty_uniform_result<V>(reference_scale: f64) -> MergeRefineResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    MergeRefineResult {
        regions: Vec::new(),
        report: MergeRefineReport {
            reference_scale,
            absolute_tolerance: 0.0,
            error_bound: 0.0,
            merge_policy: MergePolicy::Exact,
            application_error_bound: 0.0,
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
    let indexed_jobs: Vec<(usize, Job)> = jobs.into_iter().enumerate().collect();
    let (dispatch_jobs, dispatch_order) =
        reorder_for_lpt(lanes.lane_count(), indexed_jobs, |(_, job)| cost_fn(job));
    let first_failed = AtomicUsize::new(usize::MAX);
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..n_jobs).map(|_| None).collect());

    let outcome = map_in_lanes(lanes, dispatch_jobs, |(job_idx, job), lane| {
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
        Ok(results) => restore_canonical_order(dispatch_order, results)?,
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
    truncation: &TruncationOptions,
    session: &mut Session<'_>,
) -> Result<Stage0Outcome<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let image = apply_subset_term_with_truncation_on_session(
        &job.term,
        job.term_center,
        binding,
        truncation,
        session,
    )?;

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
    })
}

fn build_level_jobs<V>(
    level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    geometry: &ScheduleGeometry,
    level_index: usize,
    filter: &OutputFilter,
    counters: &mut MergeCounters,
) -> Result<Vec<ButterflyJob<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Deterministically advance every axis that still has an output bit at
    // `level_index`. One input bit is dropped and one output bit is fixed per
    // active axis; no axis ever stops early.
    let active_axes: Vec<usize> = geometry
        .axes
        .iter()
        .enumerate()
        .filter(|(_, axis)| level_index <= axis.outputs.len())
        .map(|(axis_index, _)| axis_index)
        .collect();

    let mut jobs = Vec::new();
    for (region, items) in level {
        let wanted = filter.wanted_for(region.spectator);
        let child_keys = geometry.child_keys(
            &region,
            &active_axes,
            wanted,
            (usize::MAX, "max_work_items"),
        )?;
        counters.record_refinement(active_axes.len(), child_keys.len())?;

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
            let child_projector = geometry.output_projector(&child_key)?;
            for (parent_input, siblings) in &shared_inputs {
                jobs.push(ButterflyJob {
                    child_key: child_key.clone(),
                    child_projector: child_projector.clone(),
                    parent_input: parent_input.clone(),
                    siblings: Arc::clone(siblings),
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
    session: &mut Session<'_>,
) -> Result<ButterflyOutcome<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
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
    if options.is_truncating() {
        compression_attempts = 1;
        let before = options.compute_error_bound.then(|| value.clone());
        value.truncate_on_session(center, options.truncation, session)?;
        if value.max_bond_dim() < transient {
            compressions = 1;
        }
        if let Some(before) = before {
            // Measure the exact local truncation residual `‖before − value‖_F` on
            // the lane's explicit session so `report().error_bound` reports a
            // genuine finite L2 bound whenever truncation ran.
            residual =
                MergeExecution::Session(session).difference_norm(before.data(), value.data())?;
        }
    }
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
    })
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
    region_errors: Vec<f64>,
}

fn assemble_level<V>(
    outcomes: Vec<ButterflyOutcome<V>>,
    counters: &mut MergeCounters,
) -> Result<LevelAssembly<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut next: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> = BTreeMap::new();
    let mut region_errors: BTreeMap<OutputKey, f64> = BTreeMap::new();
    let mut level_additions = 0usize;
    let mut level_compression_attempts = 0usize;
    let mut level_compressions = 0usize;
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
        }
    }
    let live_items: usize = next.values().map(BTreeMap::len).sum();
    Ok(LevelAssembly {
        next,
        live_items,
        additions: level_additions,
        compression_attempts: level_compression_attempts,
        compressions: level_compressions,
        region_errors: region_errors.into_values().collect(),
    })
}

struct UniformRunSummary {
    scale: f64,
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
        absolute_tolerance: 0.0,
        error_bound,
        merge_policy: MergePolicy::Exact,
        application_error_bound: 0.0,
        levels: level_reports,
        level_count: output_depth,
        applied_operator_count,
        additions: counters.additions,
        projections: counters.projections,
        dropped_terms: 0,
        dropped_error: 0.0,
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
/// summed in canonical `InputKey` order using the resolved [`GroupSum::Exact`]
/// engine in `options.contraction` within
/// `options.contraction.group_sum_limit_bytes`. When `options.truncation`
/// sets a policy or bond cap, it bounds both Stage 0 leaf operator application
/// and each butterfly merge at `center`. [`MergeRefineReport::error_bound`]
/// reports only the accumulated butterfly merge-level truncation error (`0.0`
/// when no butterfly truncation runs or when `options.compute_error_bound` is
/// `false`); Stage 0 leaf application truncation is unmeasured, so `error_bound`
/// can be `0.0` at `output_depth = Some(0)` even when Stage 0 truncates.
///
/// For caller-owned parallel lanes, call
/// [`schedule_merge_refine_uniform_on_lanes`]. For adaptive error-budgeted
/// refinement, call [`super::schedule_merge_refine`].
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for unsupported adaptive
/// knobs (`merge_policy != MergePolicy::Exact`, non-`Exact` `application`),
/// invalid truncation/contraction/depth/region/coverage options,
/// [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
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
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping);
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
/// Results are bit-for-bit identical across lane counts (and identical to
/// [`schedule_merge_refine_uniform`]) when every lane runs a deterministic
/// serial engine (such as `CpuEngine::serial()`), and errors are reported in
/// canonical job order with cooperative cancellation of later jobs.
/// [`MergeRefineReport::error_bound`] reports only the accumulated butterfly
/// merge-level truncation error (`0.0` when no butterfly truncation runs or
/// when `options.compute_error_bound` is `false`); Stage 0 leaf application
/// truncation is unmeasured, so `error_bound` can be `0.0` at
/// `output_depth = Some(0)` even when Stage 0 truncates.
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
/// names a transformed-axis (`selection`) site;
/// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` names a site
/// outside the layout or not projected by every preimage patch;
/// [`PartitionedTreeTNError::SiteIndexMismatch`] when an `item_sites` index has
/// a dimension different from the layout;
/// [`PartitionedTreeTNError::InvalidOptions`] when
/// `options.merge_refine.merge_policy` is not [`MergePolicy::Exact`], when
/// `options.merge_refine.application` is not [`OperatorApplication::Exact`],
/// for invalid truncation or contraction options, a non-binary or empty
/// selection, an `output_depth` above the longest coordinate group, invalid
/// `coordinate_groups`, `output_regions`, or `output_regions_by_spectator`
/// (including setting both `output_regions` and `output_regions_by_spectator`,
/// or a spectator key constraining selected axes), `max_work_items` below the
/// input-leaf count, or a preimage whose leaves do not satisfy
/// `options.merge_refine.coverage`; [`PartitionedTreeTNError::InvalidCenter`]
/// when `center` is absent from the preimage topology;
/// [`PartitionedTreeTNError::RefinementTooLarge`] when spectator refinement
/// exceeds `max_work_items` or `max_terms`;
/// [`PartitionedTreeTNError::ResourceLimit`] when live work items or retained
/// terms exceed their limits (under spectator-group batching, `value` is the
/// accumulated per-level count at the batch that tripped the limit), or when an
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
/// use std::collections::HashMap;
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::{
///         schedule_merge_refine_uniform_on_lanes, ReconstructionTarget, SubsetOperatorOptions,
///         UniformMergeRefineOptions,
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
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping);
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
///
/// let result = schedule_merge_refine_uniform_on_lanes(
///     &mut lanes,
///     &preimage,
///     &0,
///     &operator,
///     std::slice::from_ref(&site),
///     &SubsetOperatorOptions { unitary: true },
///     &UniformMergeRefineOptions::default(),
///     None,
/// )?;
/// assert_eq!(result.report().stopped_regions, 0);
/// assert_eq!(result.report().region_count, 2);
/// assert_eq!(result.report().error_bound, 0.0);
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
    let plan = validate_uniform_plan(preimage, selection, options, item_sites)?;
    if plan.is_empty {
        return Ok(empty_uniform_result(preimage.reference_scale()));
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
    let centers = ReconstructionTarget::validate_exact_zipup_centers(&terms, &fused_operator)?;
    let scale = finite(amplification * preimage.reference_scale())?;

    let stage0_jobs = build_stage0_jobs(terms, centers, &plan.geometry, &plan.filter)?;
    let applied_operator_count = stage0_jobs.len();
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
                        &options.truncation,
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
    for out in stage0_outcomes {
        normalization_projections =
            checked_add(normalization_projections, out.normalization_projections)?;
        for (output_key, input_key, value) in out.entries {
            level
                .entry(output_key)
                .or_default()
                .insert(input_key, value);
        }
    }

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
    let mut work_items_per_level = vec![0usize; plan.output_depth + 1];
    work_items_per_level[0] = stage0_live_items;
    let mut level_additions = vec![0usize; plan.output_depth];
    let mut level_compression_attempts = vec![0usize; plan.output_depth];
    let mut level_compressions = vec![0usize; plan.output_depth];
    let mut level_region_errors: Vec<Vec<f64>> = vec![Vec::new(); plan.output_depth];

    let final_level = if plan.output_depth == 0 {
        level
    } else {
        // Stream independent spectator groups in contiguous batches sized by
        // each spectator's estimated peak filtered work across levels, so
        // non-uniform filters (such as triangular regions) pack small
        // spectators together to saturate `lanes` while bounding peak memory.
        let mut pending_spectators: Vec<(OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>)> =
            level.into_iter().collect();
        let mut pending_work: Vec<Vec<usize>> = pending_spectators
            .iter()
            .map(|(key, items)| {
                estimate_spectator_level_work(
                    &plan.geometry,
                    plan.output_depth,
                    &plan.filter,
                    key.spectator,
                    items.keys(),
                )
            })
            .collect();
        let lane_budget = lanes.lane_count().max(1);

        let mut assembled_final: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> =
            BTreeMap::new();
        while !pending_spectators.is_empty() {
            let take = next_spectator_batch_len(&pending_work, lane_budget);
            pending_work.drain(..take);
            let mut batch_level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> =
                pending_spectators.drain(..take).collect();

            for (level_index, level_work_items) in
                work_items_per_level.iter_mut().enumerate().skip(1)
            {
                let jobs = build_level_jobs(
                    std::mem::take(&mut batch_level),
                    &plan.geometry,
                    level_index,
                    &plan.filter,
                    &mut counters,
                )?;
                let level_groups = group_jobs_by_item_sites(
                    jobs,
                    plan.resolved_item_sites.as_deref(),
                    |job, resolved| {
                        item_group_key(&plan.geometry.spectators[job.child_key.spectator], resolved)
                    },
                )?;
                let outcomes: Vec<ButterflyOutcome<V>> = run_jobs_on_lanes_lpt(
                    lanes,
                    level_groups,
                    |group| {
                        group.iter().fold(WorkCost::ZERO, |acc, job| {
                            acc.add(WorkCost::sum_subdomains(job.siblings.iter()))
                        })
                    },
                    |group, session| {
                        group
                            .into_iter()
                            .map(|job| {
                                execute_butterfly_job_on_session(job, center, options, session)
                            })
                            .collect::<Result<Vec<_>>>()
                    },
                )?
                .into_iter()
                .flatten()
                .collect();
                let assembled = assemble_level(outcomes, &mut counters)?;
                let slot = level_index - 1;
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
                level_region_errors[slot].extend(assembled.region_errors);
                batch_level = assembled.next;
            }
            assembled_final.extend(batch_level);
        }
        assembled_final
    };

    let mut level_reports = Vec::with_capacity(plan.output_depth);
    let mut total_error_bound = 0.0_f64;
    for slot in 0..plan.output_depth {
        let level_error_bound = level_region_errors[slot]
            .iter()
            .try_fold(0.0_f64, |total, &region_err| {
                finite(total.hypot(region_err))
            })?;
        total_error_bound = finite(total_error_bound + level_error_bound)?;
        level_reports.push(MergeRefineLevelReport {
            level: slot + 1,
            merging_levels_left: None,
            allocated_error: 0.0,
            error_bound: level_error_bound,
            remaining_before: 0.0,
            remaining_after: 0.0,
            budget_spent: 0.0,
            unused_allocation: 0.0,
            additions: level_additions[slot],
            compression_attempts: level_compression_attempts[slot],
            compressions: level_compressions[slot],
            dropped_terms: 0,
        });
    }

    finalize_uniform_result(
        final_level,
        &plan.geometry,
        UniformRunSummary {
            scale,
            error_bound: total_error_bound,
            output_depth: plan.output_depth,
            applied_operator_count,
            counters,
            work_items_per_level,
            level_reports,
        },
    )
}

#[cfg(test)]
mod tests;
