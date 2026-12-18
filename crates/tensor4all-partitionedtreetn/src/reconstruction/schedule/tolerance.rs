//! Tolerance-only metadata planning and candidate selection.

use super::*;

type Level<V> = BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>>;

#[derive(Debug, Clone, Copy)]
pub(super) struct Plan {
    /// Whether the forecast finds an input sibling pair at this level.
    pub active: bool,
    /// `L_t`: active levels at or after this level, up to the executed depth.
    /// Only an active level divides its remaining allowance by it.
    pub merging_levels_left: usize,
}

/// Predict key collisions without tensors, truncated at the executed depth.
pub(super) fn plan<V>(
    preimage: &ReconstructionTarget<V>,
    geometry: &ScheduleGeometry,
    depth: usize,
) -> Result<Vec<Plan>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut cells: BTreeMap<usize, BTreeSet<InputKey>> = BTreeMap::new();
    for (projector, groups) in preimage.patch_projectors().zip(&geometry.source_groups) {
        let key = geometry
            .input_prefix(projector)
            .ok_or_else(|| invalid("validated input prefix could not be represented"))?;
        for &group in groups {
            cells.entry(group).or_default().insert(key.clone());
        }
    }
    forecast(geometry, cells, depth)
}

fn forecast(
    geometry: &ScheduleGeometry,
    mut cells: BTreeMap<usize, BTreeSet<InputKey>>,
    depth: usize,
) -> Result<Vec<Plan>> {
    let mut plans = Vec::with_capacity(depth);
    for level_index in 1..=depth {
        let mut active = false;
        for keys in cells.values_mut() {
            let mut parents = BTreeSet::new();
            for key in &*keys {
                if !parents.insert(geometry.merged_input(key, level_index)) {
                    active = true;
                }
            }
            *keys = parents;
        }
        plans.push(Plan {
            active,
            merging_levels_left: 0,
        });
    }
    let mut left = 0usize;
    for step in plans.iter_mut().rev() {
        if step.active {
            left = checked_add(left, 1)?;
        }
        step.merging_levels_left = left;
    }
    Ok(plans)
}

#[derive(Debug, Clone, Copy)]
struct MergeShape {
    parents: usize,
    pairs: usize,
}

fn merge_shape<V>(
    geometry: &ScheduleGeometry,
    level_index: usize,
    items: &BTreeMap<InputKey, Item<V>>,
) -> Result<MergeShape>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut parents = BTreeSet::new();
    let mut pairs = 0usize;
    for key in items.keys() {
        if !parents.insert(geometry.merged_input(key, level_index)) {
            pairs = checked_add(pairs, 1)?;
        }
    }
    Ok(MergeShape {
        parents: parents.len(),
        pairs,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unsplit,
    Single(usize),
    Joint,
}

impl Kind {
    fn priority(self) -> (usize, usize) {
        match self {
            Self::Joint => (0, 0),
            Self::Single(axis) => (1, axis),
            Self::Unsplit => (2, 0),
        }
    }
}

/// A candidate owns both its representation and its retained-error ledger.
struct Candidate<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    regions: Vec<ChildRegion<V>>,
    parameters: usize,
    kind: Kind,
    retained: RetainedWork,
}

/// Actual nonempty items and terms, including earlier selected regions.
#[derive(Clone, Copy, Default)]
struct RetainedWork {
    items: usize,
    terms: usize,
}

impl RetainedWork {
    fn include<V>(
        &mut self,
        items: &BTreeMap<InputKey, Item<V>>,
        options: &MergeRefineOptions<V>,
    ) -> Result<()>
    where
        V: Clone + Hash + Eq + Send + Sync + Debug,
    {
        let terms = items
            .values()
            .try_fold(0usize, |total, item| checked_add(total, item.terms.len()))?;
        self.include_counts(items.len(), terms, options)
    }

    fn include_counts<V>(
        &mut self,
        items: usize,
        terms: usize,
        options: &MergeRefineOptions<V>,
    ) -> Result<()>
    where
        V: Clone + Hash + Eq + Send + Sync + Debug,
    {
        self.items = checked_add(self.items, items)?;
        self.terms = checked_add(self.terms, terms)?;
        for (value, maximum, limit) in [
            (self.items, options.max_work_items, "max_work_items"),
            (self.terms, options.max_terms, "max_terms"),
        ] {
            if value > maximum {
                return Err(PartitionedTreeTNError::ResourceLimit {
                    operation: "tolerance merge-refine retained candidate",
                    limit,
                    value,
                });
            }
        }
        Ok(())
    }
}

fn prefers(
    probe_parameters: usize,
    probe: Kind,
    incumbent_parameters: usize,
    incumbent: Kind,
) -> bool {
    (probe_parameters, probe.priority()) < (incumbent_parameters, incumbent.priority())
}

/// Bound key metadata before tensor work; retained budgets are checked afterward.
fn child_limit<V>(context: &ProbeContext<'_, V>, shape: MergeShape) -> Result<(usize, &'static str)>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    if shape.parents == 0 {
        return Err(invalid(
            "a tolerance candidate needs at least one input parent",
        ));
    }
    // Key metadata has its own bounded planning cost. Parent counts are upper
    // bounds before restriction, not actual retained items or terms.
    Ok((context.options.max_work_items, "max_work_items"))
}

/// Inputs shared by every region trial in a prepared level.
struct LevelTrial<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    context: &'a ProbeContext<'ctx, V>,
    level_index: usize,
    wanted: Option<&'a [InputKey]>,
    allowance: f64,
    total_pairs: usize,
}

impl<'level, 'ctx, V> LevelTrial<'level, 'ctx, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn region_trial<'trial>(
        &'trial self,
        region: &'trial OutputKey,
        items: &'trial BTreeMap<InputKey, Item<V>>,
        shape: MergeShape,
    ) -> Result<RegionTrial<'trial, 'ctx, V>>
    where
        'level: 'trial,
    {
        let budget = if self.total_pairs == 0 {
            0.0
        } else {
            finite(self.allowance * (shape.pairs as f64 / self.total_pairs as f64).sqrt())?
        };
        Ok(RegionTrial {
            context: self.context,
            region,
            items,
            wanted: self.wanted,
            budget,
            shape,
            max_children: child_limit(self.context, shape)?,
        })
    }

    /// Keep fallible region setup and candidate selection in one ordered trial.
    fn run_region(
        &self,
        region: &OutputKey,
        items: &BTreeMap<InputKey, Item<V>>,
        shape: MergeShape,
        retained: RetainedWork,
        counters: &mut MergeCounters,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Candidate<V>> {
        let trial = self.region_trial(region, items, shape)?;
        trial.choose(self.level_index, retained, counters, execution)
    }
}

/// Candidates of one region already merged on the lanes, not yet consumed.
type Wave<V> = Vec<(Kind, Result<parallel::CandidateBatchResult<V>>)>;

/// Immutable inputs and allocation shared by alternative probes of one region.
///
/// The retained prefix of earlier regions is not stored here: each call to
/// [`RegionTrial::candidate`], [`RegionTrial::probe`] and [`RegionTrial::choose`]
/// takes it as an argument.
struct RegionTrial<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    context: &'a ProbeContext<'ctx, V>,
    region: &'a OutputKey,
    items: &'a BTreeMap<InputKey, Item<V>>,
    wanted: Option<&'a [InputKey]>,
    budget: f64,
    shape: MergeShape,
    max_children: (usize, &'static str),
}

impl<'a, 'ctx, V> RegionTrial<'a, 'ctx, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn batch_request(
        &self,
        axes: &[usize],
    ) -> Result<parallel::CandidateBatchRequest<'a, 'ctx, V>> {
        let mut keys =
            self.context
                .geometry
                .child_keys(self.region, axes, self.wanted, self.max_children)?;
        keys.sort();
        // Empty children found during tensor work never change this fixed allocation.
        let share = if self.shape.pairs == 0 || keys.is_empty() {
            0.0
        } else {
            finite(self.budget / (keys.len() as f64).sqrt() / self.shape.pairs as f64)?
        };
        Ok(parallel::CandidateBatchRequest {
            context: ProbeContext {
                share,
                ..*self.context
            },
            items: self.items,
            keys,
        })
    }

    fn accept_candidate(
        &self,
        mut regions: Vec<ChildRegion<V>>,
        kind: Kind,
        mut retained: RetainedWork,
    ) -> Result<Candidate<V>> {
        let mut parameters = 0usize;
        for (_, items, _) in &mut regions {
            items.retain(|_, item| !item.terms.is_empty());
            // INVARIANT: the incoming prefix only affects these per-child
            // admission checks. Shares and candidate costs use local inputs.
            retained.include(items, self.context.options)?;
            parameters = checked_add(parameters, region_parameters(items)?)?;
        }
        Ok(Candidate {
            regions,
            parameters,
            kind,
            retained,
        })
    }

    /// Build one candidate: restrict and merge each planned child of `axes`.
    ///
    /// `retained` is the incoming prefix. It only feeds the per-child admission
    /// checks; child keys, shares and parameters depend on local inputs alone.
    /// The returned candidate carries the prefix advanced by its own children.
    fn candidate(
        &self,
        axes: &[usize],
        kind: Kind,
        retained: RetainedWork,
        counters: &mut MergeCounters,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Candidate<V>> {
        let request = self.batch_request(axes)?;
        let mut regions = Vec::with_capacity(request.keys.len());
        for key in request.keys {
            let projector = request.context.geometry.output_projector(&key)?;
            let mut incurred = 0.0;
            let merged = restrict_and_merge(
                &request.context,
                request.items,
                &projector,
                counters,
                &mut incurred,
                execution,
            )?;
            regions.push((key, merged, incurred));
        }
        self.accept_candidate(regions, kind, retained)
    }

    /// Merge `candidates` together on the lanes, for [`Self::take`] to consume.
    ///
    /// Returns an empty wave on one engine or one lane. `take` then computes each
    /// candidate when it is needed, so only the incumbent and one probe are live.
    fn prepare(
        &self,
        candidates: &[(Kind, &[usize])],
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Wave<V>> {
        let MergeExecution::Lanes(lanes) = execution else {
            return Ok(Vec::new());
        };
        if lanes.lane_count() < 2 {
            return Ok(Vec::new());
        }
        // A planning error belongs to its own candidate and is met in `take`.
        let mut wave = Vec::with_capacity(candidates.len());
        let mut requests = Vec::with_capacity(candidates.len());
        let mut planned = Vec::with_capacity(candidates.len());
        for &(kind, axes) in candidates {
            match self.batch_request(axes) {
                Ok(request) => {
                    requests.push(request);
                    planned.push(kind);
                }
                Err(error) => wave.push((kind, Err(error))),
            }
        }
        let batches = parallel::restrict_and_merge_candidate_requests_on_lanes(
            lanes,
            requests,
            self.context.options.max_parallel_leaf_applications,
        )?;
        if batches.len() != planned.len() {
            return Err(invalid("a candidate wave changed its length"));
        }
        wave.extend(planned.into_iter().zip(batches));
        Ok(wave)
    }

    /// The candidate of `kind`, from `wave` if it was prepared there.
    ///
    /// INVARIANT: only planning, before any merge, and admission, after all of
    /// them, raise `ResourceLimit`. A rejected probe thus charges the same work
    /// whether it was prepared or not.
    fn take(
        &self,
        wave: &mut Wave<V>,
        axes: &[usize],
        kind: Kind,
        retained: RetainedWork,
        counters: &mut MergeCounters,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Candidate<V>> {
        let Some(position) = wave.iter().position(|(prepared, _)| *prepared == kind) else {
            return self.candidate(axes, kind, retained, counters, execution);
        };
        let batch = wave.swap_remove(position).1?;
        batch.accounting.replay(counters)?;
        self.accept_candidate(batch.regions, kind, retained)
    }

    /// Resource limits reject an optional split, not the feasible incumbent.
    /// Numerical, validation and backend errors still abort the schedule.
    fn probe(
        &self,
        wave: &mut Wave<V>,
        axes: &[usize],
        kind: Kind,
        retained: RetainedWork,
        counters: &mut MergeCounters,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Option<Candidate<V>>> {
        match self.take(wave, axes, kind, retained, counters, execution) {
            Ok(candidate) => Ok(Some(candidate)),
            Err(PartitionedTreeTNError::ResourceLimit { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Select the unsplit candidate, a single-axis split or the joint split.
    ///
    /// Every candidate and probe starts from the same incoming `retained`
    /// prefix, never from the incumbent's ledger. With several lanes the
    /// candidates are prepared in three waves: the unsplit one, all single-axis
    /// probes (or the forced split), and the joint probe. They are consumed here
    /// in the same order as without lanes.
    fn choose(
        &self,
        level_index: usize,
        retained: RetainedWork,
        counters: &mut MergeCounters,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Candidate<V>> {
        let context = self.context;
        let region = self.region;

        let mut wave = self.prepare(&[(Kind::Unsplit, &[])], execution)?;
        let mut incumbent =
            self.take(&mut wave, &[], Kind::Unsplit, retained, counters, execution)?;
        let unsplit_parameters = incumbent.parameters;
        let axes = context.geometry.refining_axes_with_cap(
            region,
            level_index,
            context.options.output_split_depth,
        );
        if context
            .options
            .output_split_depth
            .is_some_and(|depth| axes.iter().any(|&axis| region.prefix[axis].0 < depth))
        {
            // A requested shallow layout is part of the output contract: split
            // every eligible axis through that depth even when an adaptive probe
            // would retain fewer parameters without splitting.
            let mut wave = self.prepare(&[(Kind::Joint, &axes)], execution)?;
            let forced = self.take(&mut wave, &axes, Kind::Joint, retained, counters, execution)?;
            counters.record_refinement(axes.len(), forced.regions.len())?;
            return Ok(forced);
        }
        let singles: Vec<_> = axes
            .iter()
            .map(|axis| (Kind::Single(*axis), std::slice::from_ref(axis)))
            .collect();
        let mut wave = self.prepare(&singles, execution)?;
        let mut passing = Vec::new();
        for &axis in &axes {
            let Some(probe) = self.probe(
                &mut wave,
                &[axis],
                Kind::Single(axis),
                retained,
                counters,
                execution,
            )?
            else {
                continue;
            };
            if split_pays(unsplit_parameters, probe.parameters) {
                passing.push(axis);
                if prefers(
                    probe.parameters,
                    probe.kind,
                    incumbent.parameters,
                    incumbent.kind,
                ) {
                    incumbent = probe;
                }
            }
            // The losing probe (or replaced incumbent) is released here. Besides the
            // incumbent and this probe, only the wave's later probes own candidate
            // tensors, and without a wave there are none.
        }
        if let Some(probe) = if passing.len() > 1 {
            let mut wave = self.prepare(&[(Kind::Joint, &passing)], execution)?;
            self.probe(
                &mut wave,
                &passing,
                Kind::Joint,
                retained,
                counters,
                execution,
            )?
        } else {
            None
        } {
            if split_pays(unsplit_parameters, probe.parameters)
                && prefers(
                    probe.parameters,
                    probe.kind,
                    incumbent.parameters,
                    incumbent.kind,
                )
            {
                incumbent = probe;
            }
        }
        let refined_axes = match incumbent.kind {
            Kind::Unsplit => 0,
            Kind::Single(_) => 1,
            Kind::Joint => passing.len(),
        };
        if refined_axes > 0 {
            counters.record_refinement(refined_axes, incumbent.regions.len())?;
        }
        counters.stopped_regions =
            checked_add(counters.stopped_regions, axes.len() - refined_axes)?;
        Ok(incumbent)
    }
}

pub(super) fn advance<V>(
    context: &ProbeContext<'_, V>,
    level: Level<V>,
    level_index: usize,
    wanted: Option<&[InputKey]>,
    allowance: f64,
    counters: &mut MergeCounters,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<(Level<V>, BTreeMap<OutputKey, f64>)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if matches!(context.options.merge_policy, MergePolicy::Tolerance)
        && let MergeExecution::Lanes(lanes) = execution
        && let Some(result) = parallel::advance_level_wide_pair_parallelism(
            context,
            &level,
            level_index,
            wanted,
            allowance,
            counters,
            lanes,
        )?
    {
        return Ok(result);
    }
    let shapes = level
        .values()
        .map(|items| merge_shape(context.geometry, level_index, items))
        .collect::<Result<Vec<_>>>()?;
    let total_pairs = shapes
        .iter()
        .try_fold(0usize, |total, shape| checked_add(total, shape.pairs))?;
    let trial = LevelTrial {
        context,
        level_index,
        wanted,
        allowance,
        total_pairs,
    };
    let mut next = BTreeMap::new();
    let mut components = BTreeMap::new();
    let mut retained = RetainedWork::default();
    // INVARIANT: shapes and level entries use the same deterministic BTree order.
    for ((region, items), shape) in level.into_iter().zip(shapes) {
        let chosen = trial.run_region(&region, &items, shape, retained, counters, execution)?;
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
    Ok((next, components))
}

mod parallel;

#[cfg(test)]
mod tests;
