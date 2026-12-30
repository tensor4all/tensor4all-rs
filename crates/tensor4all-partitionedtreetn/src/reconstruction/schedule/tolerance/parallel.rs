//! Pooled sibling-pair merges for tolerance scheduling on caller-owned lanes.
//!
//! A level is pooled as a whole when no region needs an adaptive probe: each
//! region either splits every eligible axis because `output_split_depth` forces
//! it, or has no axis left to refine and only merges its input siblings. In a
//! level with an adaptive probe the regions run in order, and
//! [`RegionTrial::choose`] pools the candidates of one region in waves.

use std::num::NonZeroUsize;

use super::super::super::lanes::run_bounded_jobs_on_lanes;
use super::*;

type OrderedJobResults<Out> = Vec<((usize, usize), Result<Out>)>;
type CandidateOutputMap<V> = BTreeMap<OutputKey, (BTreeMap<InputKey, Item<V>>, f64)>;
type AdvancedLevel<V> = Option<(Level<V>, BTreeMap<OutputKey, f64>)>;

struct ParentSources<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    parent: InputKey,
    children: Vec<(InputKey, &'a Item<V>)>,
}

struct CandidateStartJob<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    request_index: usize,
    context: ProbeContext<'ctx, V>,
    output: OutputKey,
    parent: InputKey,
    projector: Projector,
    left_key: InputKey,
    left: &'a Item<V>,
    right: Option<(InputKey, &'a Item<V>)>,
}

struct CandidateStepJob<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    request_index: usize,
    context: ProbeContext<'ctx, V>,
    output: OutputKey,
    parent: InputKey,
    projector: Projector,
    left: Item<V>,
    right_key: InputKey,
    right: &'a Item<V>,
}

/// One pair job's place in the serial order, and what it produced.
struct CandidateJobOutcome<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    request_index: usize,
    output: OutputKey,
    parent: InputKey,
    /// The input item at which the serial loop performs this merge, or meets its
    /// error.
    operation_key: InputKey,
    /// The parent's running sum, and the charge of the merge if there was one.
    merged: Result<(Item<V>, Option<CandidatePairCharge>)>,
}

struct CandidatePairCharge {
    counters: MergeCounters,
    incurred: f64,
}

pub(super) struct CandidateBatchRequest<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    pub(super) context: ProbeContext<'ctx, V>,
    pub(super) items: &'a BTreeMap<InputKey, Item<V>>,
    pub(super) keys: Vec<OutputKey>,
}

pub(super) struct CandidateBatchResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    pub(super) regions: Vec<ChildRegion<V>>,
    pub(super) accounting: CandidateAccounting,
}

/// The work of one pooled candidate, kept apart from the schedule's counters
/// until the coordinator consumes the candidate.
#[derive(Default)]
pub(super) struct CandidateAccounting {
    /// Every counter but `dropped_error`, which stays zero here.
    counters: MergeCounters,
    /// The dropped norms in serial order: output child, then right sibling.
    dropped_norms: Vec<f64>,
}

impl CandidateAccounting {
    fn record_pair(&mut self, mut pair: MergeCounters) -> Result<()> {
        // INVARIANT: a scheduled item holds at most one term, so one pair merge
        // drops at most one norm and its subtotal is that norm.
        let dropped = std::mem::take(&mut pair.dropped_error);
        if dropped > 0.0 {
            self.dropped_norms.push(dropped);
        }
        self.counters.merge_parallel(pair)
    }

    /// Charge the candidate to `total` as the serial loop would have.
    ///
    /// `dropped_error` is one running sum over the schedule, so its norms are
    /// added one by one; adding a subtotal would round differently.
    pub(super) fn replay(self, total: &mut MergeCounters) -> Result<()> {
        total.merge_parallel(self.counters)?;
        for norm in self.dropped_norms {
            total.dropped_error = finite(total.dropped_error + norm)?;
        }
        Ok(())
    }
}

struct CandidateRegionSummary {
    item_count: usize,
    term_count: usize,
    parameters: Result<usize>,
}

struct CandidateSummary {
    regions: Vec<CandidateRegionSummary>,
    accounting: CandidateAccounting,
}

enum UnsplitBatch<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    Forced(Result<CandidateSummary>),
    Unsplit(Result<CandidateBatchResult<V>>),
}

struct LevelRegionPlan {
    key: OutputKey,
    shape: MergeShape,
    axes: Vec<usize>,
    forced: bool,
}

fn summarize_candidate_batch<V>(mut batch: CandidateBatchResult<V>) -> Result<CandidateSummary>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut regions = Vec::with_capacity(batch.regions.len());
    for (_, mut items, _) in batch.regions.drain(..) {
        items.retain(|_, item| !item.terms.is_empty());
        let term_count = items
            .values()
            .try_fold(0usize, |total, item| checked_add(total, item.terms.len()))?;
        regions.push(CandidateRegionSummary {
            item_count: items.len(),
            term_count,
            parameters: region_parameters(&items),
        });
    }
    Ok(CandidateSummary {
        regions,
        accounting: batch.accounting,
    })
}

fn pair_job_cost<V>(left: &Item<V>, right: Option<&Item<V>>) -> u128
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let Some(right) = right else {
        return 0;
    };
    let combined_rank = left.max_rank() as u128 + right.max_rank() as u128;
    combined_rank
        .saturating_mul(combined_rank)
        .saturating_mul(combined_rank)
}

pub(super) fn run_cost_ordered_jobs_on_lanes<Job, Out, F>(
    lanes: &mut hataori_tenferro::TenferroLanes,
    jobs: Vec<(usize, usize, u128, Job)>,
    limit: Option<NonZeroUsize>,
    f: F,
) -> Result<OrderedJobResults<Out>>
where
    Job: Send,
    Out: Send,
    F: Fn(Job, &mut Session<'_>) -> Result<Out> + Sync,
{
    let mut jobs: Vec<_> = jobs
        .into_iter()
        .map(|(request_index, local_order, cost, job)| ((request_index, local_order), cost, job))
        .collect();
    jobs.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let indexed: Vec<_> = jobs
        .into_iter()
        .map(|(order, _, job)| (order, job))
        .collect();
    let mut results = run_bounded_jobs_on_lanes(lanes, indexed, limit, |(order, job), session| {
        Ok((order, f(job, session)))
    })?;
    results.sort_by_key(|result| result.0);
    Ok(results)
}

/// Restrict the first two children of an input parent and merge them.
fn start_candidate_job<V>(
    job: CandidateStartJob<'_, '_, V>,
    session: &mut Session<'_>,
) -> CandidateJobOutcome<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let left = job
        .left
        .restrict(&job.projector, &mut MergeExecution::Session(session));
    match (left, job.right) {
        (Ok(left), Some((right_key, right))) => step_candidate_job(
            CandidateStepJob {
                request_index: job.request_index,
                context: job.context,
                output: job.output,
                parent: job.parent,
                projector: job.projector,
                left,
                right_key,
                right,
            },
            session,
        ),
        (left, _) => CandidateJobOutcome {
            request_index: job.request_index,
            output: job.output,
            parent: job.parent,
            operation_key: job.left_key,
            merged: left.map(|left| (left, None)),
        },
    }
}

/// Merge the next child of an input parent into the parent's running sum.
fn step_candidate_job<V>(
    job: CandidateStepJob<'_, '_, V>,
    session: &mut Session<'_>,
) -> CandidateJobOutcome<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut execution = MergeExecution::Session(session);
    let mut merge = || {
        let right = job.right.restrict(&job.projector, &mut execution)?;
        let mut counters = MergeCounters::default();
        let mut incurred = 0.0;
        let item = merge_items(
            &job.left,
            &right,
            &job.context,
            &mut counters,
            &mut incurred,
            &mut execution,
        )?;
        counters.additions = checked_add(counters.additions, 1)?;
        Ok((item, Some(CandidatePairCharge { counters, incurred })))
    };
    let merged = merge();
    CandidateJobOutcome {
        request_index: job.request_index,
        output: job.output,
        parent: job.parent,
        operation_key: job.right_key,
        merged,
    }
}

/// Merge parent groups for several candidates through one lane pool.
///
/// Each merge round includes jobs from every request. Jobs use the estimated
/// cost `(chi_left + chi_right)^3`; result and error ordering remains canonical.
/// At most `limit` jobs run at once (all lanes when `None`).
pub(super) fn restrict_and_merge_candidate_requests_on_lanes<'a, 'ctx, V>(
    lanes: &mut hataori_tenferro::TenferroLanes,
    requests: Vec<CandidateBatchRequest<'a, 'ctx, V>>,
    limit: Option<NonZeroUsize>,
) -> Result<Vec<Result<CandidateBatchResult<V>>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if requests.is_empty() {
        return Ok(Vec::new());
    }

    let mut groups_by_request = Vec::with_capacity(requests.len());
    let mut projectors_by_request = Vec::with_capacity(requests.len());
    for request in &requests {
        let mut grouped: BTreeMap<InputKey, Vec<(InputKey, &Item<V>)>> = BTreeMap::new();
        for (key, item) in request.items {
            grouped
                .entry(
                    request
                        .context
                        .geometry
                        .merged_input(key, request.context.level_index),
                )
                .or_default()
                .push((key.clone(), item));
        }
        groups_by_request.push(
            grouped
                .into_iter()
                .map(|(parent, children)| ParentSources { parent, children })
                .collect::<Vec<_>>(),
        );
        projectors_by_request.push(
            request
                .keys
                .iter()
                .map(|key| Ok((key.clone(), request.context.geometry.output_projector(key)?)))
                .collect::<Result<Vec<_>>>()?,
        );
    }

    let mut start_jobs = Vec::new();
    for (request_index, request) in requests.iter().enumerate() {
        let groups = &groups_by_request[request_index];
        for (output_index, (output, projector)) in
            projectors_by_request[request_index].iter().enumerate()
        {
            for (group_index, group) in groups.iter().enumerate() {
                let Some((left_key, left)) = group.children.first() else {
                    return Err(invalid("pair-level parent group has no source items"));
                };
                let right = group
                    .children
                    .get(1)
                    .map(|(key, item)| (key.clone(), *item));
                let local_order = checked_add(
                    output_index
                        .checked_mul(groups.len())
                        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?,
                    group_index,
                )?;
                let cost = pair_job_cost(left, right.as_ref().map(|(_, item)| *item));
                start_jobs.push((
                    request_index,
                    local_order,
                    cost,
                    CandidateStartJob {
                        request_index,
                        context: request.context.clone(),
                        output: output.clone(),
                        parent: group.parent.clone(),
                        projector: projector.clone(),
                        left_key: left_key.clone(),
                        left,
                        right,
                    },
                ));
            }
        }
    }

    let start_results =
        run_cost_ordered_jobs_on_lanes(lanes, start_jobs, limit, |job, session| {
            Ok(start_candidate_job(job, session))
        })?;

    let mut states = BTreeMap::new();
    let mut charges = Vec::new();
    let mut errors = Vec::new();
    let mut collect = |states: &mut BTreeMap<_, _>, outcome: CandidateJobOutcome<V>| {
        let operation = (
            outcome.request_index,
            outcome.output.clone(),
            outcome.operation_key,
        );
        match outcome.merged {
            Ok((item, charge)) => {
                charges.extend(charge.map(|charge| (operation, charge)));
                states.insert(
                    (outcome.request_index, outcome.output, outcome.parent),
                    item,
                );
            }
            Err(error) => errors.push((operation, error)),
        }
    };
    for (_, outcome) in start_results {
        collect(&mut states, outcome?);
    }

    let max_children = groups_by_request
        .iter()
        .flatten()
        .map(|group| group.children.len())
        .max()
        .unwrap_or(0);
    for child_index in 2..max_children {
        let mut step_jobs = Vec::new();
        for (request_index, request) in requests.iter().enumerate() {
            let groups = &groups_by_request[request_index];
            for (output_index, (output, projector)) in
                projectors_by_request[request_index].iter().enumerate()
            {
                for (group_index, group) in groups.iter().enumerate() {
                    let Some((right_key, right)) = group.children.get(child_index) else {
                        continue;
                    };
                    let state_key = (request_index, output.clone(), group.parent.clone());
                    let Some(left) = states.remove(&state_key) else {
                        continue;
                    };
                    let local_order = checked_add(
                        output_index
                            .checked_mul(groups.len())
                            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?,
                        group_index,
                    )?;
                    let cost = pair_job_cost(&left, Some(*right));
                    step_jobs.push((
                        request_index,
                        local_order,
                        cost,
                        CandidateStepJob {
                            request_index,
                            context: request.context.clone(),
                            output: output.clone(),
                            parent: group.parent.clone(),
                            projector: projector.clone(),
                            left,
                            right_key: right_key.clone(),
                            right,
                        },
                    ));
                }
            }
        }
        let step_results =
            run_cost_ordered_jobs_on_lanes(lanes, step_jobs, limit, |job, session| {
                Ok(step_candidate_job(job, session))
            })?;
        for (_, outcome) in step_results {
            collect(&mut states, outcome?);
        }
    }
    // The serial loop visits a candidate's output children in key order and, for
    // each, the input items in key order. With several axes the items of different
    // parents interleave, so the parent and the round do not give this order.
    errors.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut request_errors: Vec<Option<PartitionedTreeTNError>> = std::iter::repeat_with(|| None)
        .take(requests.len())
        .collect();
    for ((request_index, _, _), error) in errors {
        request_errors[request_index].get_or_insert(error);
    }

    // Accumulate residuals in canonical request/output/right-sibling order.
    charges.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut request_accounting: Vec<_> = (0..requests.len())
        .map(|_| CandidateAccounting::default())
        .collect();
    let mut incurred_by_output: Vec<BTreeMap<OutputKey, f64>> = requests
        .iter()
        .map(|request| request.keys.iter().cloned().map(|key| (key, 0.0)).collect())
        .collect();
    for ((request_index, output, _), charge) in charges {
        request_accounting[request_index].record_pair(charge.counters)?;
        let incurred = incurred_by_output[request_index]
            .get_mut(&output)
            .ok_or_else(|| invalid("pair-level accounting lost its output region"))?;
        *incurred = finite(*incurred + charge.incurred)?;
    }

    for (request_index, request) in requests.iter().enumerate() {
        let projection_count = request
            .items
            .len()
            .checked_mul(2)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
        for _ in &projectors_by_request[request_index] {
            let counters = &mut request_accounting[request_index].counters;
            counters.projections = checked_add(counters.projections, projection_count)?;
        }
    }

    let mut outputs: Vec<CandidateOutputMap<V>> = requests
        .iter()
        .enumerate()
        .map(|(request_index, _)| {
            projectors_by_request[request_index]
                .iter()
                .map(|(key, _)| {
                    (
                        key.clone(),
                        (
                            BTreeMap::new(),
                            incurred_by_output[request_index]
                                .get(key)
                                .copied()
                                .unwrap_or(0.0),
                        ),
                    )
                })
                .collect()
        })
        .collect();
    for ((request_index, region, parent), item) in states {
        let Some((region_items, _)) = outputs
            .get_mut(request_index)
            .and_then(|candidate| candidate.get_mut(&region))
        else {
            return Err(invalid(
                "pair-level merge produced an unknown output region",
            ));
        };
        region_items.insert(parent, item);
    }

    let mut batches = Vec::with_capacity(requests.len());
    for (request_index, output) in outputs.into_iter().enumerate() {
        if let Some(error) = request_errors[request_index].take() {
            batches.push(Err(error));
            continue;
        }
        let regions = output
            .into_iter()
            .map(|(key, (items, incurred))| (key, items, incurred))
            .collect();
        batches.push(Ok(CandidateBatchResult {
            regions,
            accounting: std::mem::take(&mut request_accounting[request_index]),
        }));
    }
    Ok(batches)
}

pub(super) fn advance_level_wide_pair_parallelism<V>(
    context: &ProbeContext<'_, V>,
    level: &Level<V>,
    level_index: usize,
    wanted: Option<&[InputKey]>,
    allowance: f64,
    counters: &mut MergeCounters,
    lanes: &mut hataori_tenferro::TenferroLanes,
) -> Result<AdvancedLevel<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if level.is_empty() {
        return Ok(None);
    }
    let split_cap = context.options.output_split_depth;

    let mut plans = Vec::with_capacity(level.len());
    let shapes = level
        .values()
        .map(|items| merge_shape(context.geometry, level_index, items))
        .collect::<Result<Vec<_>>>()?;
    let total_pairs = shapes
        .iter()
        .try_fold(0usize, |total, shape| checked_add(total, shape.pairs))?;
    if total_pairs == 0 {
        return Ok(None);
    }
    let trial = LevelTrial {
        context,
        level_index,
        wanted,
        allowance,
        total_pairs,
    };
    let mut unsplit_requests = Vec::with_capacity(level.len());
    for ((region, items), shape) in level.iter().zip(shapes.iter()) {
        let axes = context
            .geometry
            .refining_axes_with_cap(region, level_index, split_cap);
        // The same test as the serial `RegionTrial::choose`.
        let forced =
            split_cap.is_some_and(|depth| axes.iter().any(|&axis| region.prefix[axis].0 < depth));
        if !forced && !axes.is_empty() {
            // The joint probe depends on the single-axis results, and admission on
            // the earlier regions: `RegionTrial::choose` pools such a region alone.
            return Ok(None);
        }
        let region_trial = trial.region_trial(region, items, *shape)?;
        unsplit_requests.push(region_trial.batch_request(&[])?);
        plans.push(LevelRegionPlan {
            key: region.clone(),
            shape: *shape,
            axes,
            forced,
        });
    }

    let limit = context.options.max_parallel_leaf_applications;
    let unsplit_batches =
        restrict_and_merge_candidate_requests_on_lanes(lanes, unsplit_requests, limit)?;
    if unsplit_batches.len() != plans.len() {
        return Err(invalid("level-wide unsplit batch count changed"));
    }
    let mut unsplit = Vec::with_capacity(plans.len());
    let mut forced_requests = Vec::new();
    let mut forced_regions = Vec::new();
    for (index, (plan, batch)) in plans.iter().zip(unsplit_batches).enumerate() {
        if plan.forced {
            unsplit.push(UnsplitBatch::Forced(
                batch.and_then(summarize_candidate_batch),
            ));
            let items = level
                .get(&plan.key)
                .ok_or_else(|| invalid("level-wide region disappeared"))?;
            let region_trial = trial.region_trial(&plan.key, items, plan.shape)?;
            forced_requests.push(region_trial.batch_request(&plan.axes)?);
            forced_regions.push(index);
        } else {
            unsplit.push(UnsplitBatch::Unsplit(batch));
        }
    }
    let forced_batches =
        restrict_and_merge_candidate_requests_on_lanes(lanes, forced_requests, limit)?;
    if forced_batches.len() != forced_regions.len() {
        return Err(invalid("level-wide forced batch count changed"));
    }
    let mut forced_by_region: Vec<Option<Result<CandidateBatchResult<V>>>> =
        std::iter::repeat_with(|| None).take(plans.len()).collect();
    for (region_index, batch) in forced_regions.into_iter().zip(forced_batches) {
        forced_by_region[region_index] = Some(batch);
    }

    let mut next = BTreeMap::new();
    let mut components = BTreeMap::new();
    let mut retained = RetainedWork::default();
    for (index, plan) in plans.iter().enumerate() {
        let region_trial = trial.region_trial(
            &plan.key,
            level
                .get(&plan.key)
                .ok_or_else(|| invalid("level-wide region disappeared"))?,
            plan.shape,
        )?;
        let chosen = match std::mem::replace(
            &mut unsplit[index],
            UnsplitBatch::Unsplit(Err(invalid("level-wide candidate was consumed"))),
        ) {
            UnsplitBatch::Forced(unsplit_result) => {
                let summary = unsplit_result?;
                summary.accounting.replay(counters)?;
                // The unsplit candidate is constructed and admitted before the
                // forced candidate in the serial schedule. Apply that admission
                // against the same incoming prefix, then discard its tensors.
                let mut unsplit_retained = retained;
                let mut unsplit_parameters = 0usize;
                for child in summary.regions {
                    unsplit_retained.include_counts(
                        child.item_count,
                        child.term_count,
                        context.options,
                    )?;
                    unsplit_parameters = checked_add(unsplit_parameters, child.parameters?)?;
                }
                let batch = forced_by_region[index]
                    .take()
                    .ok_or_else(|| invalid("level-wide forced candidate is missing"))??;
                batch.accounting.replay(counters)?;
                let forced = region_trial.accept_candidate(batch.regions, Kind::Joint, retained)?;
                counters.record_refinement(plan.axes.len(), forced.regions.len())?;
                // Keep the unsplit trial live through this point: its retained
                // state is intentionally not used as the forced candidate's base.
                let _ = (unsplit_retained, unsplit_parameters);
                forced
            }
            UnsplitBatch::Unsplit(unsplit_result) => {
                let batch = unsplit_result?;
                batch.accounting.replay(counters)?;
                region_trial.accept_candidate(batch.regions, Kind::Unsplit, retained)?
            }
        };
        retained = chosen.retained;
        for (key, items, incurred) in chosen.regions {
            if incurred > 0.0 {
                components.insert(key.clone(), incurred);
            }
            if items.values().all(|item| item.terms.is_empty()) {
                continue;
            }
            next.insert(key, items);
        }
    }

    Ok(Some((next, components)))
}
