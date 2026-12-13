//! Level-wide tolerance scheduling on caller-owned lanes.
//!
//! A level is pooled when no region needs an adaptive probe: each region
//! either splits every eligible axis because `output_split_depth` forces it,
//! or has no axis left to refine and only merges its input siblings. A level
//! with an adaptive probe runs serially, since its candidates depend on each
//! other.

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

struct CandidateMergeResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    request_index: usize,
    output: OutputKey,
    parent: InputKey,
    item: Item<V>,
    accounting: Option<CandidatePairAccounting>,
}

struct CandidatePairAccounting {
    request_index: usize,
    output: OutputKey,
    operation_key: InputKey,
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
    pub(super) counters: MergeCounters,
}

struct CandidateRegionSummary {
    item_count: usize,
    term_count: usize,
    parameters: Result<usize>,
}

struct CandidateSummary {
    regions: Vec<CandidateRegionSummary>,
    counters: MergeCounters,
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
        counters: batch.counters,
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

fn run_cost_ordered_jobs_on_lanes<Job, Out, F>(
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

/// Merge parent groups for several candidates through one level-wide lane pool.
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
                .entry(ScheduleGeometry::input_parent(key))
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
                let Some((_, left)) = group.children.first() else {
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
                        left,
                        right,
                    },
                ));
            }
        }
    }

    let mut errors: Vec<(usize, usize, usize, PartitionedTreeTNError)> = Vec::new();
    let start_results =
        run_cost_ordered_jobs_on_lanes(lanes, start_jobs, limit, |job, session| {
            let mut execution = MergeExecution::Session(session);
            let left = job.left.restrict(&job.projector, &mut execution)?;
            let (item, accounting) = if let Some((right_key, right)) = job.right {
                let right = right.restrict(&job.projector, &mut execution)?;
                let mut local_counters = MergeCounters::default();
                let mut incurred = 0.0;
                let item = merge_items(
                    &left,
                    &right,
                    &job.context,
                    &mut local_counters,
                    &mut incurred,
                    &mut execution,
                )?;
                local_counters.additions = checked_add(local_counters.additions, 1)?;
                (
                    item,
                    Some(CandidatePairAccounting {
                        request_index: job.request_index,
                        output: job.output.clone(),
                        operation_key: right_key,
                        counters: local_counters,
                        incurred,
                    }),
                )
            } else {
                (left, None)
            };
            Ok(CandidateMergeResult {
                request_index: job.request_index,
                output: job.output,
                parent: job.parent,
                item,
                accounting,
            })
        })?;

    let mut states = BTreeMap::new();
    let mut accounting = Vec::new();
    for ((request_index, local_order), outcome) in start_results {
        match outcome {
            Ok(result) => {
                if let Some(pair_accounting) = result.accounting {
                    accounting.push(pair_accounting);
                }
                states.insert(
                    (result.request_index, result.output, result.parent),
                    result.item,
                );
            }
            Err(error) => errors.push((request_index, local_order, 0, error)),
        }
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
                let mut execution = MergeExecution::Session(session);
                let right = job.right.restrict(&job.projector, &mut execution)?;
                let mut local_counters = MergeCounters::default();
                let mut incurred = 0.0;
                let item = merge_items(
                    &job.left,
                    &right,
                    &job.context,
                    &mut local_counters,
                    &mut incurred,
                    &mut execution,
                )?;
                local_counters.additions = checked_add(local_counters.additions, 1)?;
                Ok(CandidateMergeResult {
                    request_index: job.request_index,
                    output: job.output.clone(),
                    parent: job.parent,
                    item,
                    accounting: Some(CandidatePairAccounting {
                        request_index: job.request_index,
                        output: job.output,
                        operation_key: job.right_key,
                        counters: local_counters,
                        incurred,
                    }),
                })
            })?;
        for ((request_index, local_order), outcome) in step_results {
            match outcome {
                Ok(result) => {
                    if let Some(pair_accounting) = result.accounting {
                        accounting.push(pair_accounting);
                    }
                    states.insert(
                        (result.request_index, result.output, result.parent),
                        result.item,
                    );
                }
                Err(error) => errors.push((request_index, local_order, child_index, error)),
            }
        }
    }
    errors.sort_by_key(|(request_index, local_order, round, _)| {
        (*request_index, *local_order, *round)
    });
    let mut request_errors: Vec<Option<PartitionedTreeTNError>> = std::iter::repeat_with(|| None)
        .take(requests.len())
        .collect();
    for (request_index, _, _, error) in errors {
        if request_errors[request_index].is_none() {
            request_errors[request_index] = Some(error);
        }
    }

    // Accumulate residuals in canonical request/output/right-sibling order.
    accounting.sort_by(|left, right| {
        (&left.request_index, &left.output, &left.operation_key).cmp(&(
            &right.request_index,
            &right.output,
            &right.operation_key,
        ))
    });
    let mut local_counters: Vec<_> = (0..requests.len())
        .map(|_| MergeCounters::default())
        .collect();
    let mut incurred_by_output: Vec<BTreeMap<OutputKey, f64>> = requests
        .iter()
        .map(|request| request.keys.iter().cloned().map(|key| (key, 0.0)).collect())
        .collect();
    for pair in accounting {
        local_counters[pair.request_index].merge_parallel(pair.counters)?;
        let incurred = incurred_by_output[pair.request_index]
            .get_mut(&pair.output)
            .ok_or_else(|| invalid("pair-level accounting lost its output region"))?;
        *incurred = finite(*incurred + pair.incurred)?;
    }

    for (request_index, request) in requests.iter().enumerate() {
        let projection_count = request
            .items
            .len()
            .checked_mul(2)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
        for _ in &projectors_by_request[request_index] {
            local_counters[request_index].projections =
                checked_add(local_counters[request_index].projections, projection_count)?;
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
            counters: std::mem::take(&mut local_counters[request_index]),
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
        .map(|items| merge_shape(items))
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
            // Adaptive single/joint probes have inter-candidate dependencies
            // that this fixed-layout batching path deliberately does not alter.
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
                counters.merge_parallel(summary.counters)?;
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
                counters.merge_parallel(batch.counters)?;
                let forced = region_trial.accept_candidate(batch.regions, Kind::Joint, retained)?;
                counters.record_refinement(plan.axes.len(), forced.regions.len())?;
                // Keep the unsplit trial live through this point: its retained
                // state is intentionally not used as the forced candidate's base.
                let _ = (unsplit_retained, unsplit_parameters);
                forced
            }
            UnsplitBatch::Unsplit(unsplit_result) => {
                let batch = unsplit_result?;
                counters.merge_parallel(batch.counters)?;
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
