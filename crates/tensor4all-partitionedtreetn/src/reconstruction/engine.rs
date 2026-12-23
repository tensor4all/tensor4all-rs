use std::{collections::HashSet, fmt::Debug, hash::Hash};

use hataori_tenferro::TenferroLanes;
use tensor4all_core::{AnyScalar, IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, ExecutionEngine};
use tensor4all_treetn::{SumEngine, TreeTN, TruncationOptions};

use super::lanes::run_on_one_lane;
use super::{
    absolute_allowance, finite, invalid, validate_tolerance, ReconstructedTreeTN,
    ReconstructionOptions, ReconstructionReport, ReconstructionTarget, ReconstructionTolerance,
    Region,
};
use crate::subdomain_tree_tn::sort_by_patch_order;
use crate::{
    DynIndex, PartitionedTreeTNError, PatchSplitStrategy, Projector, Result, SubDomainTreeTN,
};

struct Reduced<V: Clone + Hash + Eq + Send + Sync + Debug> {
    terms: Vec<SubDomainTreeTN<V>>,
    error: f64,
    merges: usize,
}

struct WorkingRegion<V: Clone + Hash + Eq + Send + Sync + Debug> {
    projector: Projector,
    source: Vec<SubDomainTreeTN<V>>,
    reduced: Reduced<V>,
    allowance: f64,
}

/// Reconstruct an orthogonal target with a fixed global L2 error allowance.
///
/// `target` owns the original data and reference scale; `center` is an existing
/// node for local compression and residual norms. `tolerance` sets
/// `delta = max(atol, rtol * target.reference_scale())`. `options` controls only representation
/// choices. No full dense tensor or initial global direct sum is constructed.
///
/// Pairwise sums are retained only when compression reduces the sum of the
/// operand ranks. Over-goal regions split only if the largest child term rank
/// improves. Candidate children are formed from original region inputs, not
/// from a truncated parent. Failed probes never consume error budget.
/// [`PatchSplitStrategy::Sequential`] considers only the next unprojected
/// nontrivial index in `patch_order`; a rejected split never skips that index.
/// [`PatchSplitStrategy::ExactParameterGain`] selects the best permitted split
/// by logical parameter count, breaking ties in `patch_order` order.
///
/// Every accepted approximation is checked by the norm of its explicit local
/// difference network. Errors are added within a region and combined by
/// `hypot` across disjoint regions. The numerical bound excludes floating-point
/// roundoff; see [`ReconstructionReport`]. The target, inputs, and
/// caller's options are unchanged. Zero tolerance retains exact terms without
/// SVD compression. Soft rank/search limits never force extra approximation.
///
/// Terms are merged pairwise, in a balanced tree, and every merge decides on
/// its own whether to keep the two terms combined (only when compression lowers
/// the rank). No sum of more than two terms is formed, so this routine takes
/// no [`SumEngine`](tensor4all_treetn::SumEngine): for two terms the binary add
/// and the N-ary direct sum do the same work.
///
/// # Errors
/// Returns `InvalidOptions` for invalid tolerances, zero rank/search limits,
/// duplicate or absent split indices; `SiteIndexMismatch` for aliased dimensions;
/// `InvalidCenter` for an absent center on a nonempty target;
/// `NonFiniteAdaptiveValue` for non-finite norms/budgets;
/// `LogicalParameterCountOverflow` for checked counts; and typed TreeTN/backend
/// errors from local products, addition, masking, compression, or residuals.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{DynIndex, IdxTensor, TreeTN, SubDomainTreeTN,
///     PartitionedTreeTN, Projector, reconstruction::*};
/// use tensor4all_tensorbackend::CpuEngine;
/// let site = DynIndex::new_dyn(2);
/// let tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?;
/// let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site, 1)])?)?,
/// ])?;
/// let target = ReconstructionTarget::from_partition(&partition, &mut CpuEngine::serial())?;
/// let output = reconstruct(&target, &0, ReconstructionTolerance { rtol: 1e-8, atol: 0.0 },
///     &ReconstructionOptions::default())?;
/// assert!((output.report().reference_scale - 5.0).abs() < 1e-12);
/// assert!(output.report().error_bound <= output.report().absolute_tolerance);
/// let dense = output.into_partition()?.to_treetn()?.to_dense()?;
/// assert_eq!(dense.to_vec::<f64>()?, vec![3.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn reconstruct<V>(
    target: &ReconstructionTarget<V>,
    center: &V,
    tolerance: ReconstructionTolerance,
    options: &ReconstructionOptions,
) -> Result<ReconstructedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let indices = validate(target, center, tolerance, options)?;
    let allowance = absolute_allowance(tolerance, target.reference_scale())?;
    let originals = target.materialize_terms(center)?;
    let projector = Projector::new();
    let reduced = reduce(&originals, &projector, center, allowance)?;
    let mut stack = vec![WorkingRegion {
        projector,
        source: originals,
        reduced,
        allowance,
    }];
    let mut regions = Vec::new();
    let mut error = 0.0_f64;
    let mut merges = 0usize;
    let mut splits = 0usize;
    let mut live_regions = 1usize;

    while let Some(region) = stack.pop() {
        let rank = max_rank(&region.reduced.terms);
        let over_goal = options.target_bond_dim.is_some_and(|goal| rank > goal);
        let mut best: Option<(usize, Vec<WorkingRegion<V>>)> = None;
        if over_goal {
            let candidate_limit = match options.split_strategy {
                PatchSplitStrategy::Sequential => 1,
                PatchSplitStrategy::ExactParameterGain => usize::MAX,
            };
            // Limit before feasibility/gain checks so Sequential never bypasses
            // an unprofitable or unaffordable prefix bit to try a later bit.
            for index in indices
                .iter()
                .filter(|index| !region.projector.is_projected_at(index) && index.dim > 1)
                .take(candidate_limit)
            {
                let Some(prospective) = live_regions.checked_add(index.dim - 1) else {
                    continue;
                };
                if prospective > options.max_regions {
                    continue;
                }
                // INVARIANT: only one best candidate and the current candidate
                // are retained; fanout is bounded by max_regions before allocation.
                let mut children = Vec::with_capacity(index.dim);
                let mut child_rank = 0;
                let mut child_count = 0usize;
                // Conservative l1 allocation also satisfies the l2 allowance
                // for disjoint children and avoids a roundoff-boundary overspend.
                let child_allowance = region.allowance / index.dim as f64;
                for coordinate in 0..index.dim {
                    let mut projector = region.projector.clone();
                    projector.insert(index.clone(), coordinate)?;
                    let mut source = Vec::with_capacity(region.source.len());
                    for original in &region.source {
                        if let Some(child) = original.project(&projector)? {
                            source.push(child);
                        }
                    }
                    let reduced = reduce(&source, &projector, center, child_allowance)?;
                    child_rank = child_rank.max(max_rank(&reduced.terms));
                    child_count = checked_add(child_count, parameter_count(&reduced.terms)?)?;
                    children.push(WorkingRegion {
                        projector,
                        source,
                        reduced,
                        allowance: child_allowance,
                    });
                }
                if child_rank < rank && best.as_ref().is_none_or(|(count, _)| child_count < *count)
                {
                    best = Some((child_count, children));
                }
            }
        }
        if let Some((_, children)) = best {
            live_regions = checked_add(live_regions, children.len() - 1)?;
            splits = checked_add(splits, 1)?;
            stack.extend(children.into_iter().rev());
        } else {
            error = finite(error.hypot(region.reduced.error))?;
            merges = checked_add(merges, region.reduced.merges)?;
            if !region.reduced.terms.is_empty() {
                regions.push(Region {
                    projector: region.projector,
                    terms: region.reduced.terms,
                });
            }
        }
    }
    let term_count = regions
        .iter()
        .try_fold(0, |n, region| checked_add(n, region.terms.len()))?;
    let max_bond_dim = regions
        .iter()
        .map(|r| max_rank(&r.terms))
        .max()
        .unwrap_or(0);
    if error > allowance {
        return Err(invalid(
            "measured reconstruction error exceeds the global allowance",
        ));
    }
    let report = ReconstructionReport {
        reference_scale: target.reference_scale(),
        absolute_tolerance: allowance,
        error_bound: error,
        region_count: regions.len(),
        term_count,
        max_bond_dim,
        split_count: splits,
        merge_count: merges,
    };
    Ok(ReconstructedTreeTN { regions, report })
}

fn validate<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    target: &ReconstructionTarget<V>,
    center: &V,
    tolerance: ReconstructionTolerance,
    options: &ReconstructionOptions,
) -> Result<Vec<DynIndex>> {
    if options.target_bond_dim == Some(0) || options.max_regions == 0 {
        return Err(invalid("target_bond_dim and max_regions must be positive"));
    }
    validate_tolerance(tolerance)?;
    if let Some(network) = &target.network {
        if network.node_index(center).is_none() {
            return Err(PartitionedTreeTNError::InvalidCenter);
        }
    }
    let all = target.logical_site_indices();
    let mut seen = HashSet::new();
    for requested in &options.patch_order {
        if !seen.insert(requested) {
            return Err(invalid(
                "patch_order must not contain duplicate full indices",
            ));
        }
        let canonical = all
            .iter()
            .find(|index| *index == requested)
            .ok_or_else(|| invalid("patch_order must belong to the target site space"))?;
        if canonical.dim != requested.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
    }
    Ok(if options.patch_order.is_empty() {
        all
    } else {
        options.patch_order.clone()
    })
}

fn reduce<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    originals: &[SubDomainTreeTN<V>],
    region: &Projector,
    center: &V,
    allowance: f64,
) -> Result<Reduced<V>> {
    // At most M initial compressions and M-1 successful pair compressions.
    // Each measured local residual gets the same globally derived allowance.
    let slots = originals
        .len()
        .checked_mul(2)
        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    let share = if slots == 0 {
        0.0
    } else {
        allowance / slots as f64
    };
    let mut current = Vec::with_capacity(originals.len());
    let mut error = 0.0;
    let mut ordered: Vec<_> = originals.iter().collect();
    sort_by_patch_order(
        &mut ordered,
        |a, b| {
            b.projector()
                .len()
                .cmp(&a.projector().len())
                .then_with(|| a.patch_order_key().cmp(b.patch_order_key()))
        },
        |patch| patch.content_digest(),
    );
    for source in ordered {
        // INVARIANT: source has already been restricted to this region. Forget
        // the finer input support only in metadata; the data remains masked.
        let source =
            SubDomainTreeTN::from_masked_data(source.data().clone(), region.clone(), None)?;
        let (term, residual) = compress(&source, center, share)?;
        error = finite(error + residual)?;
        if let Some(term) = term {
            current.push(term);
        }
    }
    let mut terminal = Vec::new();
    let mut merges = 0;
    while current.len() > 1 {
        let mut next = Vec::with_capacity(current.len().div_ceil(2));
        let mut iter = current.into_iter();
        while let Some(left) = iter.next() {
            let Some(right) = iter.next() else {
                next.push(left);
                break;
            };
            let original_rank = checked_add(left.max_bond_dim(), right.max_bond_dim())?;
            let sum = left.add(&right)?;
            let (candidate, residual) = compress(&sum, center, share)?;
            if candidate
                .as_ref()
                .is_none_or(|term| term.max_bond_dim() < original_rank)
            {
                error = finite(error + residual)?;
                merges = checked_add(merges, 1)?;
                if let Some(term) = candidate {
                    next.push(term);
                }
            } else {
                terminal.push(left);
                terminal.push(right);
            }
        }
        current = next;
    }
    terminal.extend(current);
    Ok(Reduced {
        terms: terminal,
        error,
        merges,
    })
}

fn compress<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    source: &SubDomainTreeTN<V>,
    center: &V,
    allowance: f64,
) -> Result<(Option<SubDomainTreeTN<V>>, f64)> {
    let norm = finite(source.norm()?)?;
    if norm <= allowance {
        return Ok((None, norm));
    }
    let (candidate, residual) = truncate_toward_allowance(source, center, allowance)?;
    Ok((Some(candidate), residual))
}

/// Truncate `source` toward the SVD allowance derived from `allowance`.
///
/// Shared by the greedy reconstruction engine, the merge-refine schedule, and
/// the sibling merge of patched interpolation results, so all of them measure
/// a candidate residual the same way. Returns the candidate, which
/// is `source` itself when truncation is disabled, cannot pay for itself, or
/// exceeds the allowance, together with the measured residual against
/// `source`.
///
/// # Errors
/// Propagates canonicalization, SVD, remasking, and norm errors.
pub(crate) fn truncate_toward_allowance<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    source: &SubDomainTreeTN<V>,
    center: &V,
    allowance: f64,
) -> Result<(SubDomainTreeTN<V>, f64)> {
    MergeExecution::Legacy.truncate_toward_allowance(source, center, allowance)
}

pub fn truncate_toward_allowance_on_session<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    source: &SubDomainTreeTN<V>,
    center: &V,
    allowance: f64,
    session: &mut Session<'_>,
) -> Result<(SubDomainTreeTN<V>, f64)> {
    MergeExecution::Session(session).truncate_toward_allowance(source, center, allowance)
}

/// Numerical route selected by the reconstruction driver for an entire trial.
pub(super) enum MergeExecution<'a, 'engine> {
    Legacy,
    Session(&'a mut Session<'engine>),
    Lanes(&'a mut TenferroLanes),
}

pub(super) fn host_session(exec: &mut dyn ExecutionEngine) -> Result<Session<'_>> {
    if exec.target().allocation_domain().is_some() {
        return Err(invalid(
            "explicit merge-refine requires a host execution engine",
        ));
    }
    Ok(Session::new(exec))
}

pub(super) fn ensure_untracked_tree<V>(tree: &TreeTN<IdxTensor, V>) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    if tree
        .node_indices()
        .into_iter()
        .any(|node| tree.tensor(node).is_some_and(IdxTensor::tracks_grad))
    {
        return Err(invalid("explicit merge-refine requires untracked tensors"));
    }
    Ok(())
}

/// Where the truncations of the current thread spent their time, since the last
/// [`take_truncation_times`] (tensor4all-meta#194, prototype only).
#[derive(Clone, Copy, Debug, Default)]
pub struct TruncationTimes {
    /// Seconds in the canonical sweeps with SVD.
    pub sweep: f64,
    /// Seconds measuring the residual against the source.
    pub check: f64,
    /// Truncation attempts; more than one per call after a missed allowance.
    pub attempts: usize,
}

thread_local! {
    static TRUNCATION_TIMES: std::cell::Cell<TruncationTimes> = const {
        std::cell::Cell::new(TruncationTimes { sweep: 0.0, check: 0.0, attempts: 0 })
    };
}

/// Return the truncation times of this thread and reset them.
pub fn take_truncation_times() -> TruncationTimes {
    TRUNCATION_TIMES.take()
}

/// Maximum number of per-edge cutoff attempts in [`MergeExecution::truncate_toward_allowance`].
///
/// The first attempt budgets `allowance / sqrt(edges)` per edge, matching
/// quadrature accumulation of canonical-sweep residuals across bonds. Each
/// retry halves that local threshold (`local *= 0.5`, quartering the squared
/// SVD cutoff). Six attempts (initial plus five halvings, down to
/// `allowance / (32 * sqrt(edges))`) reach or beat the previous linear
/// `allowance / (2 * edges)` per-edge bound for every tree with up to 256
/// edges while keeping worst-case fallback cost strictly bounded.
const MAX_TRUNCATION_ATTEMPTS: usize = 6;

impl MergeExecution<'_, '_> {
    pub(super) fn project<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        value: &SubDomainTreeTN<V>,
        projector: &Projector,
    ) -> Result<Option<SubDomainTreeTN<V>>> {
        match self {
            Self::Legacy => value.project(projector),
            Self::Session(session) => value.project_on_session(projector, session),
            Self::Lanes(lanes) => run_on_one_lane(lanes, |session| {
                value.project_on_session(projector, session)
            }),
        }
    }

    pub(super) fn add<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        left: &SubDomainTreeTN<V>,
        right: &SubDomainTreeTN<V>,
    ) -> Result<SubDomainTreeTN<V>> {
        match self {
            Self::Legacy => left.add(right),
            Self::Session(session) => left.add_on_session(right, session),
            Self::Lanes(lanes) => {
                run_on_one_lane(lanes, |session| left.add_on_session(right, session))
            }
        }
    }

    pub(super) fn norm<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        value: &SubDomainTreeTN<V>,
    ) -> Result<f64> {
        match self {
            Self::Legacy => value.norm(),
            Self::Session(session) => value.norm_on_session(session),
            Self::Lanes(lanes) => run_on_one_lane(lanes, |session| value.norm_on_session(session)),
        }
    }

    pub(super) fn difference_norm<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        before: &TreeTN<IdxTensor, V>,
        after: &TreeTN<IdxTensor, V>,
    ) -> Result<f64> {
        let residual = match self {
            Self::Legacy => before.axpby(1.0, after, -1.0)?.norm()?,
            Self::Session(session) => {
                let negative = after.scale_on_session(AnyScalar::new_real(-1.0), session)?;
                TreeTN::exact_sum_on_session(&[before, &negative], SumEngine::Binary, session)?
                    .network
                    .norm_on_session(session)?
            }
            Self::Lanes(lanes) => run_on_one_lane(lanes, |session| {
                let negative = after.scale_on_session(AnyScalar::new_real(-1.0), session)?;
                Ok(
                    TreeTN::exact_sum_on_session(&[before, &negative], SumEngine::Binary, session)?
                        .network
                        .norm_on_session(session)?,
                )
            })?,
        };
        finite(residual)
    }

    pub(super) fn truncate_toward_allowance<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        source: &SubDomainTreeTN<V>,
        center: &V,
        allowance: f64,
    ) -> Result<(SubDomainTreeTN<V>, f64)> {
        let (candidate, residual, _attempts) =
            self.truncate_toward_allowance_with_attempts(source, center, allowance)?;
        Ok((candidate, residual))
    }

    fn truncate_toward_allowance_with_attempts<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
        &mut self,
        source: &SubDomainTreeTN<V>,
        center: &V,
        allowance: f64,
    ) -> Result<(SubDomainTreeTN<V>, f64, usize)> {
        let edges = source.node_count().saturating_sub(1);
        if !allowance.is_finite() || allowance <= 0.0 || edges == 0 || source.max_bond_dim() <= 1 {
            return Ok((source.clone(), 0.0, 0));
        }
        let mut local = allowance / (edges as f64).sqrt();
        let mut prev_cutoff: Option<f64> = None;
        let mut attempts = 0usize;
        for _ in 0..MAX_TRUNCATION_ATTEMPTS {
            let cutoff = local * local;
            if !cutoff.is_finite() || prev_cutoff == Some(cutoff) {
                break;
            }
            prev_cutoff = Some(cutoff);
            attempts += 1;
            let policy = SvdTruncationPolicy::new(cutoff)
                .with_absolute()
                .with_squared_values()
                .with_discarded_tail_sum();
            let options = TruncationOptions::default().with_svd_policy(policy);
            let begin = std::time::Instant::now();
            let mut candidate = source.clone();
            let candidate = match self {
                Self::Legacy => {
                    candidate.truncate(center, options)?;
                    // Restore exact support zeros even if factorization introduced roundoff.
                    SubDomainTreeTN::new(candidate.into_data(), source.projector().clone())?
                }
                Self::Session(session) => {
                    candidate.truncate_on_session(center, options, session)?;
                    // Session truncation restores support before publishing the candidate.
                    candidate.without_budget_squared()
                }
                Self::Lanes(lanes) => {
                    return run_on_one_lane(lanes, |session| {
                        let mut execution = MergeExecution::Session(session);
                        execution.truncate_toward_allowance_with_attempts(source, center, allowance)
                    });
                }
            };
            let sweep = begin.elapsed().as_secs_f64();
            let residual = self.difference_norm(source.data(), candidate.data())?;
            let check = begin.elapsed().as_secs_f64() - sweep;
            let mut times = TRUNCATION_TIMES.get();
            times.sweep += sweep;
            times.check += check;
            times.attempts += 1;
            TRUNCATION_TIMES.set(times);
            if residual <= allowance {
                return Ok((candidate, residual, attempts));
            }
            local *= 0.5;
        }
        Ok((source.clone(), 0.0, attempts))
    }
}

fn max_rank<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    terms: &[SubDomainTreeTN<V>],
) -> usize {
    terms
        .iter()
        .map(SubDomainTreeTN::max_bond_dim)
        .max()
        .unwrap_or(0)
}

pub(super) fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)
}

/// Total stored parameters of a term list.
///
/// The region engine uses it to pick the cheapest of its candidate splits (it
/// splits only when the children lower the retained rank); the merge-refine
/// schedule uses it in its split guard, against the merged unsplit candidate.
pub(super) fn parameter_count<V: Clone + Hash + Eq + Ord + Send + Sync + Debug>(
    terms: &[SubDomainTreeTN<V>],
) -> Result<usize> {
    terms.iter().try_fold(0, |total, term| {
        checked_add(total, crate::patching::logical_parameter_count(term)?)
    })
}

#[cfg(test)]
mod tests;
