use crate::TreeTciEvaluationStats;

/// One completed iteration of the optimization loop, as [`TreeTciObserver::iteration`] receives it.
///
/// The values are the ones the run records for the iteration. `max_bond_dim` is
/// `ranks[iteration]` and `error` is `errors[iteration]` of the returned result,
/// bitwise. `error` is the maximum of the local bond residuals and the global
/// search residuals of the swept approximation, normalized when requested.
/// It is a sampled diagnostic, not an error bound: a small value, and a
/// `Converged` termination built on it, do not certify the full-network
/// error. The callback runs after that search; any newly injected pivots are
/// only processed by the next iteration's sweep.
///
/// Only the optimizer builds one.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct TreeTciIteration<'a> {
    /// Zero-based index of the iteration.
    pub iteration: usize,
    /// Maximum bond dimension after the iteration, `ranks[iteration]` of the result.
    pub max_bond_dim: usize,
    /// Recorded error of the iteration (see [`crate::StopRule`]), `errors[iteration]` of the result.
    ///
    /// Sampled, not a bound on the full-network error.
    pub error: f64,
    /// Evaluation accounting of the run so far; it never decreases between calls.
    pub evaluation: &'a TreeTciEvaluationStats,
}

/// Receives a report after every completed iteration of a TreeTCI run.
///
/// An observer is telemetry. It sees what the run has just recorded and can
/// neither change the run nor ask for an evaluation of the target function; that
/// separates it from [`EdgeVisitor`](crate::EdgeVisitor), which sets the edge
/// order and so the numerical result. The entry points take it as `&mut O`, so a
/// collector needs no interior mutability, and `&mut ()` observes nothing.
///
/// Any `FnMut(&TreeTciIteration<'_>)` closure is an observer, so a log line or
/// a record per iteration needs no struct; a type that implements the trait
/// itself is the choice when the observer carries its own state and methods.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     optimize_with_proposer, AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2,
///     TreeTciGraph, TreeTciIteration, TreeTciOptions,
/// };
///
/// let graph = TreeTciGraph::linear_chain(3)?;
/// let mut state = TreeTCI2::<f64>::new(vec![2, 2, 2], graph)?;
/// state.start(&[vec![0, 0, 0]], &[2.0])?;
/// // Remember the bond dimension after each iteration.
/// let mut max_bond_dims = Vec::new();
/// let result = optimize_with_proposer(
///     &mut state,
///     |batch: GlobalIndexBatch<'_>| Ok(vec![2.0; batch.n_points()]),
///     &TreeTciOptions::default(),
///     &DefaultProposer,
///     &AllEdges,
///     &mut |it: &TreeTciIteration<'_>| max_bond_dims.push(it.max_bond_dim),
/// )?;
/// assert_eq!(max_bond_dims, result.ranks);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait TreeTciObserver {
    /// Called once per completed iteration, after the iteration's edge updates
    /// have been recorded and before the stopping checks, so the last iteration
    /// is reported too.
    ///
    /// The number of calls equals `ranks.len()` of the returned result, and call
    /// `k` reports `ranks[k]` and `errors[k]` exactly.
    fn iteration(&mut self, it: &TreeTciIteration<'_>);
}

/// The observer that ignores every iteration: pass `&mut ()` to observe nothing.
impl TreeTciObserver for () {
    fn iteration(&mut self, _it: &TreeTciIteration<'_>) {}
}

/// A closure observer: each completed iteration calls it once.
impl<F> TreeTciObserver for F
where
    F: FnMut(&TreeTciIteration<'_>),
{
    fn iteration(&mut self, it: &TreeTciIteration<'_>) {
        self(it)
    }
}
