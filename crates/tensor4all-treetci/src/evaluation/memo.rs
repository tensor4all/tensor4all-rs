//! Caller-owned target evaluation memo shared across continued TreeTCI calls.

use crate::batch::EVALUATION_CHUNK_POINTS;
use crate::evaluation::{build_cache, BatchExecution, CachedExecution, Compatibility, Structured};
use crate::materialize::to_treetn_chunked;
use crate::optimize::{
    optimize_with_streams, validate_global_search_starts, with_seeded_streams, RandomStreams,
};
use crate::{
    AllEdges, EdgeVisitor, GlobalIndexBatch, PivotCandidateProposer, TreeTCI2,
    TreeTciBatchEvaluator, TreeTciError, TreeTciEvaluationStats, TreeTciObserver,
    TreeTciOptimizationResult, TreeTciOptions, TreeTciResult,
};
use tensor4all_core::{CommonScalar, IdxTensor, MultiIndexCache};
use tensor4all_tensorbackend::FullPivLuScalar;
use tensor4all_treetn::TreeTN;

enum MemoSlot<T>
where
    T: Clone + Send + Sync + 'static,
{
    /// Freshly created or cleared; not yet bound to an index space or cache limit.
    Unbound,
    /// Bound to an uncached run (`evaluation_cache_bytes: None`).
    Disabled { local_dims: Vec<usize> },
    /// Bound to an active target cache created from `evaluation_cache_bytes: Some(_)`.
    Enabled(MultiIndexCache<T>),
}

/// Caller-owned target evaluation memo that outlives individual TreeTCI calls.
///
/// Standalone [`crate::optimize_with_proposer`] and
/// [`crate::optimize_with_proposer_with_rng`] calls drop their memo on return,
/// so each continued call starts cold and a following [`crate::to_treetn`]
/// re-evaluates the target at every pivot tensor entry. Owning a
/// `TreeTciEvaluationMemo` keeps the target memo alive across repeated
/// optimization calls (for example when raising `max_bond_dim`) and into
/// [`Self::to_treetn`].
///
/// # Lifetime and invalidation
///
/// The memo is owned by the caller and retains its hash tables (bounded by
/// [`TreeTciOptions::evaluation_cache_bytes`]) until [`Self::clear`] or drop.
/// Caching remains opt-in through [`TreeTciOptions::evaluation_cache_bytes`]:
///
/// - On the first optimization call, the memo binds to `state.local_dims()`
///   and `options.evaluation_cache_bytes`.
/// - When `evaluation_cache_bytes` is `Some(bytes)`, retained evaluations are
///   reused by subsequent calls on the same memo, including keyed lookup during
///   [`Self::to_treetn`].
/// - When `evaluation_cache_bytes` is `None`, no cache is allocated and every
///   call evaluates the target directly, matching the uncached standalone entry
///   points. Calling [`Self::to_treetn`] on an unbound memo also runs uncached
///   and binds the memo to `(state.local_dims(), None)`.
/// - The memo assumes `evaluate` returns a fixed value for each multi-index
///   throughout the memo's lifetime. It cannot detect if a caller supplies a
///   different target closure on the same index space; call [`Self::clear`] (or
///   construct a fresh memo) before switching target functions.
/// - Later calls on the same memo must use the same `local_dims` and
///   `evaluation_cache_bytes` setting; passing a different index space or cache
///   limit without calling [`Self::clear`] returns
///   [`TreeTciError::InvalidConfiguration`].
///
/// # Examples
///
/// ```
/// use std::cell::Cell;
/// use tensor4all_treetci::{
///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
///     TreeTciGraph, TreeTciOptions,
/// };
///
/// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
/// state.add_global_pivots(&[vec![0, 0]])?;
/// state.set_max_sample_value(1.0);
///
/// let evals = Cell::new(0usize);
/// let mut evaluate = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<f64>> {
///     evals.set(evals.get() + batch.n_points());
///     Ok((0..batch.n_points())
///         .map(|p| if batch.get(0, p) == batch.get(1, p) { 1.0 } else { 0.0 })
///         .collect())
/// };
///
/// let mut memo = TreeTciEvaluationMemo::<f64>::new();
/// let capped = TreeTciOptions {
///     max_bond_dim: Some(1),
///     max_iter: 3,
///     enable_global_pivots: false,
///     evaluation_cache_bytes: Some(1024),
///     ..Default::default()
/// };
/// memo.optimize_with_proposer(&mut state, &mut evaluate, &capped, &DefaultProposer, &AllEdges, &mut ())?;
/// let uncapped = TreeTciOptions { max_bond_dim: None, ..capped };
/// memo.optimize_with_proposer(&mut state, &mut evaluate, &uncapped, &DefaultProposer, &AllEdges, &mut ())?;
///
/// let evals_before_materialize = evals.get();
/// let tn = memo.to_treetn(&state, &mut evaluate, None)?;
/// assert_eq!(evals.get(), evals_before_materialize);
/// assert_eq!(evals.get(), 4);
/// assert_eq!(memo.stats().evaluated_points, 4);
///
/// let dense = tn.contract_to_tensor()?;
/// let expected = tensor4all_core::IdxTensor::from_dense(
///     dense.indices().to_vec(),
///     vec![1.0, 0.0, 0.0, 1.0],
/// )?;
/// assert_eq!(dense.sub(&expected)?.maxabs()?, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct TreeTciEvaluationMemo<T>
where
    T: Clone + Send + Sync + 'static,
{
    slot: MemoSlot<T>,
    total_requested: usize,
    total_evaluated: usize,
}

impl<T> Default for TreeTciEvaluationMemo<T>
where
    T: Clone + Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T> std::fmt::Debug for TreeTciEvaluationMemo<T>
where
    T: Clone + Send + Sync + 'static,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeTciEvaluationMemo")
            .field("local_dims", &self.local_dims())
            .field("stats", &self.stats())
            .finish()
    }
}

impl<T> TreeTciEvaluationMemo<T>
where
    T: Clone + Send + Sync + 'static,
{
    /// Create an empty, unbound evaluation memo.
    ///
    /// The memo binds to `state.local_dims()` and
    /// `options.evaluation_cache_bytes` on the first optimization call.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::TreeTciEvaluationMemo;
    ///
    /// let memo = TreeTciEvaluationMemo::<f64>::new();
    /// assert_eq!(memo.stats().evaluated_points, 0);
    /// assert_eq!(memo.stats().retained_byte_limit, None);
    /// ```
    pub fn new() -> Self {
        Self {
            slot: MemoSlot::Unbound,
            total_requested: 0,
            total_evaluated: 0,
        }
    }

    /// Cumulative target-evaluation and memo accounting across all calls made
    /// through this memo since creation or the last [`Self::clear`].
    ///
    /// Per-call accounting for an individual optimization call is reported in
    /// [`TreeTciOptimizationResult::evaluation`]; this method includes all
    /// optimization calls and [`Self::to_treetn`] calls together.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
    ///     TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// let opt = memo.optimize_with_proposer(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &AllEdges,
    ///     &mut (),
    /// )?;
    /// let _tn = memo.to_treetn(
    ///     &state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     None,
    /// )?;
    /// assert_eq!(memo.stats().evaluated_points, opt.evaluation.evaluated_points);
    /// assert!(memo.stats().requested_points > opt.evaluation.requested_points);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn stats(&self) -> TreeTciEvaluationStats {
        let mut stats = TreeTciEvaluationStats {
            requested_points: self.total_requested,
            evaluated_points: self.total_evaluated,
            ..Default::default()
        };
        if let MemoSlot::Enabled(cache) = &self.slot {
            stats.cache_hits = cache.hits();
            stats.cache_misses = cache.misses();
            stats.cached_entries = cache.len();
            stats.retained_bytes = cache.retained_bytes();
            stats.dropped_inserts = cache.dropped_inserts();
            stats.evicted_entries = cache.evicted_entries();
            stats.retained_byte_limit = Some(cache.retained_byte_limit());
        }
        stats
    }

    /// Release any retained cache tables, unbind the memo from its local
    /// dimensions and byte limit, and reset cumulative statistics to zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
    ///     TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// memo.optimize_with_proposer(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &AllEdges,
    ///     &mut (),
    /// )?;
    /// assert_eq!(memo.stats().cached_entries, 4);
    /// memo.clear();
    /// assert_eq!(memo.stats().cached_entries, 0);
    /// assert_eq!(memo.stats().evaluated_points, 0);
    /// assert_eq!(memo.stats().retained_byte_limit, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn clear(&mut self) {
        self.slot = MemoSlot::Unbound;
        self.total_requested = 0;
        self.total_evaluated = 0;
    }

    fn local_dims(&self) -> Option<&[usize]> {
        match &self.slot {
            MemoSlot::Unbound => None,
            MemoSlot::Disabled { local_dims } => Some(local_dims.as_slice()),
            MemoSlot::Enabled(cache) => Some(cache.local_dims()),
        }
    }

    fn cache_mut(&mut self) -> Option<&mut MultiIndexCache<T>> {
        match &mut self.slot {
            MemoSlot::Enabled(cache) => Some(cache),
            MemoSlot::Unbound | MemoSlot::Disabled { .. } => None,
        }
    }

    fn prepare_for_optimize(
        &mut self,
        local_dims: &[usize],
        limit: Option<usize>,
    ) -> TreeTciResult<()> {
        match &self.slot {
            MemoSlot::Unbound => {
                self.slot = match limit {
                    Some(bytes) => MemoSlot::Enabled(build_cache(local_dims, bytes)?),
                    None => MemoSlot::Disabled {
                        local_dims: local_dims.to_vec(),
                    },
                };
                Ok(())
            }
            MemoSlot::Disabled {
                local_dims: existing,
            } => {
                if existing.as_slice() != local_dims {
                    return Err(TreeTciError::InvalidConfiguration {
                        message: format!(
                            "evaluation memo is bound to local_dims {existing:?}, got {local_dims:?}; \
                             call clear() before reusing it on a different index space"
                        ),
                    });
                }
                if let Some(bytes) = limit {
                    return Err(TreeTciError::InvalidConfiguration {
                        message: format!(
                            "evaluation memo is bound with evaluation_cache_bytes = None, \
                             got Some({bytes}); call clear() before changing caching mode"
                        ),
                    });
                }
                Ok(())
            }
            MemoSlot::Enabled(cache) => {
                if cache.local_dims() != local_dims {
                    return Err(TreeTciError::InvalidConfiguration {
                        message: format!(
                            "evaluation memo is bound to local_dims {:?}, got {local_dims:?}; \
                             call clear() before reusing it on a different index space",
                            cache.local_dims()
                        ),
                    });
                }
                let expected = cache.retained_byte_limit();
                if limit != Some(expected) {
                    return Err(TreeTciError::InvalidConfiguration {
                        message: format!(
                            "evaluation memo is bound with evaluation_cache_bytes = Some({expected}), \
                             got {limit:?}; call clear() before changing caching configuration"
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    fn check_local_dims(&self, local_dims: &[usize]) -> TreeTciResult<()> {
        if let Some(existing) = self.local_dims()
            && existing != local_dims
        {
            return Err(TreeTciError::InvalidConfiguration {
                message: format!(
                    "evaluation memo is bound to local_dims {existing:?}, got {local_dims:?}; \
                     call clear() before reusing it on a different index space"
                ),
            });
        }
        Ok(())
    }

    /// Evaluate a given batch of points through the memo and return their
    /// values in the order of `points`.
    ///
    /// Binds the memo as the first optimization call does (to
    /// `state.local_dims()` and `options.evaluation_cache_bytes`). With an
    /// active cache, retained points are served from it, the misses are
    /// evaluated as one call of `evaluate` and stored; without one, the whole
    /// batch is evaluated directly. [`crate::crossinterpolate2`] evaluates its
    /// start pivots through the same path, so a hand-driven run that calls
    /// this on its start pivots, then [`TreeTCI2::set_max_sample_value`],
    /// [`Self::optimize_with_proposer`] and [`Self::to_treetn`] with the same
    /// options and seed reproduces that run bit for bit, even when the
    /// target's last bits depend on the batch a point is evaluated in. The
    /// call counts in [`Self::stats`]. An empty batch binds the memo and
    /// returns no values without calling `evaluate`.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTciError::InvalidConfiguration`] when `options` are
    /// invalid, when `points.n_sites()` differs from the number of sites of
    /// `state`, or when `state.local_dims()` or
    /// `options.evaluation_cache_bytes` disagrees with an earlier call on this
    /// memo; [`TreeTciError::IndexOutOfBounds`] when a coordinate is out of
    /// range for its site. These checks run before the memo is bound. Returns
    /// [`TreeTciError::Operation`] when cache construction fails (such as
    /// `CacheKeyError::SideKeyUnsupported`), or when `evaluate` fails or
    /// returns the wrong number of values.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cell::Cell;
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
    ///     TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// let start = vec![vec![0, 0], vec![1, 1]];
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&start)?;
    ///
    /// let evals = Cell::new(0usize);
    /// let mut evaluate = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<f64>> {
    ///     evals.set(evals.get() + batch.n_points());
    ///     Ok((0..batch.n_points())
    ///         .map(|p| if batch.get(0, p) == batch.get(1, p) { 1.0 } else { 0.0 })
    ///         .collect())
    /// };
    /// let options = TreeTciOptions {
    ///     max_iter: 2,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    ///
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let flat: Vec<usize> = start.concat();
    /// let values = memo.evaluate_batch(
    ///     &state,
    ///     &mut evaluate,
    ///     GlobalIndexBatch::new(&flat, 2, start.len())?,
    ///     &options,
    /// )?;
    /// assert_eq!(values, vec![1.0, 1.0]);
    /// state.set_max_sample_value(values.iter().map(|v| v.abs()).fold(0.0, f64::max));
    ///
    /// // The start points are served from the memo: each of the 4 points is evaluated once.
    /// memo.optimize_with_proposer(&mut state, &mut evaluate, &options, &DefaultProposer, &AllEdges, &mut ())?;
    /// assert_eq!(evals.get(), 4);
    /// assert_eq!(memo.stats().evaluated_points, 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluate_batch<F, E>(
        &mut self,
        state: &TreeTCI2<T>,
        mut evaluate: F,
        points: GlobalIndexBatch<'_>,
        options: &TreeTciOptions,
    ) -> TreeTciResult<Vec<T>>
    where
        T: FullPivLuScalar,
        F: FnMut(GlobalIndexBatch<'_>) -> std::result::Result<Vec<T>, E>,
        E: Into<anyhow::Error>,
    {
        options.validate()?;
        check_batch_in_space(points, &state.local_dims)?;
        self.prepare_for_optimize(&state.local_dims, options.evaluation_cache_bytes)?;
        if points.n_points() == 0 {
            return Ok(Vec::new());
        }

        let mut adapted = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<T>> {
            evaluate(batch).map_err(Into::into)
        };
        let mut execution = Compatibility::new(&mut adapted);
        let (outcome, stats) = {
            let mut cached = CachedExecution::with_borrowed(&mut execution, self.cache_mut());
            let outcome = cached.evaluate_given(points, "target function", "given points");
            let stats = cached.stats();
            (outcome, stats)
        };
        self.total_requested = self.total_requested.saturating_add(stats.requested_points);
        self.total_evaluated = self.total_evaluated.saturating_add(stats.evaluated_points);
        outcome
    }

    /// Optimize a TreeTCI state with a caller-supplied proposer and edge
    /// visitor, retaining target evaluations in `self` across calls.
    ///
    /// Runs the same optimization algorithm and stopping rules as
    /// [`crate::optimize_with_proposer`], but keeps any cache configured by
    /// [`TreeTciOptions::evaluation_cache_bytes`] alive in `self` instead of
    /// dropping it on return. The returned [`TreeTciOptimizationResult::evaluation`]
    /// reports this call's requests, evaluations, hits, misses, evictions, and
    /// current retained entries; [`Self::stats`] reports cumulative totals
    /// across all calls on this memo.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTciError::InvalidConfiguration`] when `options` or
    /// `options.global_search_starts` are invalid, when `visitor` does not
    /// return a permutation of the graph's edges, or when `state.local_dims()`
    /// or `options.evaluation_cache_bytes` disagrees with an earlier call on
    /// this memo. Returns [`TreeTciError::Operation`] when cache construction
    /// fails (such as `CacheKeyError::SideKeyUnsupported` or
    /// `CacheKeyError::Overflow`), when `evaluate` fails or returns the wrong
    /// number of values, or when pivot bookkeeping or materialization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
    ///     TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// let first = memo.optimize_with_proposer(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &AllEdges,
    ///     &mut (),
    /// )?;
    /// let second = memo.optimize_with_proposer(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &AllEdges,
    ///     &mut (),
    /// )?;
    /// assert_eq!(first.evaluation.evaluated_points, 4);
    /// assert_eq!(second.evaluation.evaluated_points, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn optimize_with_proposer<F, P, V, O, E>(
        &mut self,
        state: &mut TreeTCI2<T>,
        evaluate: F,
        options: &TreeTciOptions,
        proposer: &P,
        visitor: &V,
        observer: &mut O,
    ) -> TreeTciResult<TreeTciOptimizationResult>
    where
        T: FullPivLuScalar
            + CommonScalar
            + tensor4all_core::MatrixLuciScalar
            + tensor4all_core::TensorElement
            + crate::globalpivot::ScalarParts,
        F: FnMut(GlobalIndexBatch<'_>) -> std::result::Result<Vec<T>, E>,
        E: Into<anyhow::Error>,
        P: PivotCandidateProposer,
        V: EdgeVisitor,
        O: TreeTciObserver,
    {
        options.validate()?;
        with_seeded_streams(options, proposer, |streams| {
            self.run_optimize_with_streams(
                state, evaluate, options, proposer, visitor, observer, streams,
            )
        })
    }

    /// Optimize a TreeTCI state with a structured [`TreeTciBatchEvaluator`],
    /// retaining target evaluations in `self` across calls.
    ///
    /// [`Self::optimize_with_proposer`] with the target evaluated through
    /// `evaluator`: edge candidate matrices go to
    /// [`TreeTciBatchEvaluator::evaluate_candidates`] (with the memo on, as the
    /// distinct misses of each chunk), every other batch to
    /// [`TreeTciBatchEvaluator::evaluate_points`]. With the default
    /// `evaluate_candidates`, the calls, the memo traffic and the result are
    /// those of [`Self::optimize_with_proposer`] with the same flat function.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::optimize_with_proposer`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, CandidateEntries, CandidateRequest, DefaultProposer, GlobalIndexBatch,
    ///     TreeTCI2, TreeTciBatchEvaluator, TreeTciEvaluationMemo, TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// /// A constant target that counts the requests it receives by kind.
    /// #[derive(Default)]
    /// struct Counting { all: usize, pairs: usize }
    /// impl TreeTciBatchEvaluator<f64> for Counting {
    ///     type Error = anyhow::Error;
    ///     fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
    ///         Ok(vec![2.0; batch.n_points()])
    ///     }
    ///     fn evaluate_candidates(&mut self, request: CandidateRequest<'_>) -> anyhow::Result<Vec<f64>> {
    ///         match request.entries {
    ///             CandidateEntries::All => self.all += 1,
    ///             _ => self.pairs += 1,
    ///         }
    ///         Ok(vec![2.0; request.n_entries()])
    ///     }
    /// }
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// let mut target = Counting::default();
    /// let first = memo.optimize_with_evaluator(
    ///     &mut state, &mut target, &options, &DefaultProposer, &AllEdges, &mut (),
    /// )?;
    /// // The cold 2 x 2 matrix missed entirely: one `All` request.
    /// assert_eq!((target.all, target.pairs), (1, 0));
    /// assert_eq!(first.evaluation.evaluated_points, 4);
    /// // Every entry is retained now, so the second sweep makes no request.
    /// let second = memo.optimize_with_evaluator(
    ///     &mut state, &mut target, &options, &DefaultProposer, &AllEdges, &mut (),
    /// )?;
    /// assert_eq!((target.all, target.pairs), (1, 0));
    /// assert_eq!(second.evaluation.evaluated_points, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn optimize_with_evaluator<B, P, V, O>(
        &mut self,
        state: &mut TreeTCI2<T>,
        evaluator: &mut B,
        options: &TreeTciOptions,
        proposer: &P,
        visitor: &V,
        observer: &mut O,
    ) -> TreeTciResult<TreeTciOptimizationResult>
    where
        T: FullPivLuScalar
            + CommonScalar
            + tensor4all_core::MatrixLuciScalar
            + tensor4all_core::TensorElement
            + crate::globalpivot::ScalarParts,
        B: TreeTciBatchEvaluator<T>,
        P: PivotCandidateProposer,
        V: EdgeVisitor,
        O: TreeTciObserver,
    {
        options.validate()?;
        let mut execution = Structured::new(evaluator);
        with_seeded_streams(options, proposer, |streams| {
            self.optimize_through(
                state,
                &mut execution,
                options,
                proposer,
                visitor,
                observer,
                streams,
            )
        })
    }

    /// Optimize a TreeTCI state with a caller-owned random stream, retaining
    /// target evaluations in `self` across calls.
    ///
    /// Runs the same optimization algorithm and RNG stream contract as
    /// [`crate::optimize_with_proposer_with_rng`], while sharing the memo
    /// owned by `self` across continued calls and a following [`Self::to_treetn`].
    ///
    /// # Errors
    ///
    /// Returns [`TreeTciError::InvalidConfiguration`] when `options` or
    /// `options.global_search_starts` are invalid, or when `state.local_dims()`
    /// or `options.evaluation_cache_bytes` disagrees with an earlier call on
    /// this memo. Returns [`TreeTciError::Operation`] when cache construction
    /// fails (such as `CacheKeyError::SideKeyUnsupported` or
    /// `CacheKeyError::Overflow`), when `evaluate` fails or returns the wrong
    /// number of values, or when pivot bookkeeping or materialization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use rand::SeedableRng;
    /// use rand_chacha::ChaCha8Rng;
    /// use tensor4all_treetci::{
    ///     DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo, TreeTciGraph,
    ///     TreeTciOptions,
    /// };
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let mut rng = ChaCha8Rng::seed_from_u64(0);
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// let first = memo.optimize_with_proposer_with_rng(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &mut (),
    ///     &mut rng,
    /// )?;
    /// let second = memo.optimize_with_proposer_with_rng(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &mut (),
    ///     &mut rng,
    /// )?;
    /// assert_eq!(first.evaluation.evaluated_points, 4);
    /// assert_eq!(second.evaluation.evaluated_points, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn optimize_with_proposer_with_rng<F, P, R, O, E>(
        &mut self,
        state: &mut TreeTCI2<T>,
        evaluate: F,
        options: &TreeTciOptions,
        proposer: &P,
        observer: &mut O,
        rng: &mut R,
    ) -> TreeTciResult<TreeTciOptimizationResult>
    where
        T: FullPivLuScalar
            + CommonScalar
            + tensor4all_core::MatrixLuciScalar
            + tensor4all_core::TensorElement
            + crate::globalpivot::ScalarParts,
        F: FnMut(GlobalIndexBatch<'_>) -> std::result::Result<Vec<T>, E>,
        E: Into<anyhow::Error>,
        P: PivotCandidateProposer,
        O: TreeTciObserver,
        R: rand::Rng + ?Sized,
    {
        options.validate()?;
        let mut stream: &mut R = rng;
        let mut streams = RandomStreams::Shared(&mut stream);
        self.run_optimize_with_streams(
            state,
            evaluate,
            options,
            proposer,
            &AllEdges,
            observer,
            &mut streams,
        )
    }

    /// Materialize a TreeTCI state as a [`TreeTN`], reusing target values
    /// retained in `self`.
    ///
    /// Produces the same tree tensor network as [`crate::to_treetn`]. When
    /// `self` holds an active cache from earlier optimization calls with
    /// [`TreeTciOptions::evaluation_cache_bytes`], cached pivot-tensor entries
    /// are served without calling `evaluate`; only uncached or evicted points
    /// reach `evaluate` and are stored in the memo. When no cache is active
    /// (`evaluation_cache_bytes: None` or an unbound memo), every point is
    /// evaluated directly.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTciError::InvalidConfiguration`] when `state.local_dims()`
    /// disagrees with the dimensions bound to `self`,
    /// [`TreeTciError::IndexOutOfBounds`] when `center_site` is out of range,
    /// and [`TreeTciError::Operation`] when `evaluate` fails or returns the
    /// wrong number of values, a pivot set is missing or malformed, a bond
    /// rank disagrees across an edge, or a pivot solve fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciEvaluationMemo,
    ///     TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(2.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 1,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// memo.optimize_with_proposer(
    ///     &mut state,
    ///     |batch: GlobalIndexBatch<'_>| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]),
    ///     &options,
    ///     &DefaultProposer,
    ///     &AllEdges,
    ///     &mut (),
    /// )?;
    /// let mut materialize_evals = 0usize;
    /// let tn = memo.to_treetn(
    ///     &state,
    ///     |batch: GlobalIndexBatch<'_>| {
    ///         materialize_evals += batch.n_points();
    ///         Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()])
    ///     },
    ///     None,
    /// )?;
    /// assert_eq!(materialize_evals, 0);
    /// let dense = tn.contract_to_tensor()?;
    /// let expected = tensor4all_core::IdxTensor::from_dense(
    ///     dense.indices().to_vec(),
    ///     vec![2.0; 4],
    /// )?;
    /// assert_eq!(dense.sub(&expected)?.maxabs()?, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_treetn<F, E>(
        &mut self,
        state: &TreeTCI2<T>,
        mut evaluate: F,
        center_site: Option<usize>,
    ) -> TreeTciResult<TreeTN<IdxTensor, usize>>
    where
        T: FullPivLuScalar + tensor4all_core::MatrixLuciScalar + tensor4all_core::TensorElement,
        F: FnMut(GlobalIndexBatch<'_>) -> std::result::Result<Vec<T>, E>,
        E: Into<anyhow::Error>,
    {
        self.check_local_dims(&state.local_dims)?;

        let mut adapted = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<T>> {
            evaluate(batch).map_err(Into::into)
        };
        let mut execution = Compatibility::new(&mut adapted);
        self.materialize_through(state, &mut execution, center_site)
    }

    /// Materialize a TreeTCI state as a [`TreeTN`] with a structured
    /// [`TreeTciBatchEvaluator`], reusing target values retained in `self`.
    ///
    /// [`Self::to_treetn`] with the target evaluated through `evaluator`: site
    /// tensors with two or more factors are candidate matrices and go to
    /// [`TreeTciBatchEvaluator::evaluate_candidates`] (only their misses when a
    /// memo is active), single-factor site tensors to
    /// [`TreeTciBatchEvaluator::evaluate_points`].
    ///
    /// # Errors
    ///
    /// The errors of [`Self::to_treetn`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetci::{
    ///     AllEdges, DefaultProposer, GlobalIndexBatch, TreeTCI2, TreeTciBatchEvaluator,
    ///     TreeTciEvaluationMemo, TreeTciGraph, TreeTciOptions,
    /// };
    ///
    /// /// f(i, j) = i + 2 j + 1, counting the values it computes.
    /// #[derive(Default)]
    /// struct Affine { computed: usize }
    /// impl TreeTciBatchEvaluator<f64> for Affine {
    ///     type Error = anyhow::Error;
    ///     fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
    ///         self.computed += batch.n_points();
    ///         Ok((0..batch.n_points())
    ///             .map(|p| (batch.get(0, p).unwrap() + 2 * batch.get(1, p).unwrap() + 1) as f64)
    ///             .collect())
    ///     }
    /// }
    ///
    /// let mut state = TreeTCI2::<f64>::new(vec![2, 2], TreeTciGraph::linear_chain(2)?)?;
    /// state.add_global_pivots(&[vec![0, 0]])?;
    /// state.set_max_sample_value(1.0);
    /// let mut memo = TreeTciEvaluationMemo::<f64>::new();
    /// let options = TreeTciOptions {
    ///     max_iter: 3,
    ///     evaluation_cache_bytes: Some(1024),
    ///     ..Default::default()
    /// };
    /// let mut target = Affine::default();
    /// memo.optimize_with_evaluator(
    ///     &mut state, &mut target, &options, &DefaultProposer, &AllEdges, &mut (),
    /// )?;
    /// let before = target.computed;
    /// let tn = memo.to_treetn_with_evaluator(&state, &mut target, None)?;
    /// // The pivot tensors were all retained by the sweeps.
    /// assert_eq!(target.computed, before);
    /// let dense = tn.contract_to_tensor()?;
    /// let expected = tensor4all_core::IdxTensor::from_dense(
    ///     dense.indices().to_vec(),
    ///     vec![1.0, 2.0, 3.0, 4.0],
    /// )?;
    /// assert!(dense.sub(&expected)?.maxabs()? < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_treetn_with_evaluator<B>(
        &mut self,
        state: &TreeTCI2<T>,
        evaluator: &mut B,
        center_site: Option<usize>,
    ) -> TreeTciResult<TreeTN<IdxTensor, usize>>
    where
        T: FullPivLuScalar + tensor4all_core::MatrixLuciScalar + tensor4all_core::TensorElement,
        B: TreeTciBatchEvaluator<T>,
    {
        self.check_local_dims(&state.local_dims)?;
        let mut execution = Structured::new(evaluator);
        self.materialize_through(state, &mut execution, center_site)
    }

    /// Materialize through `execution`, reusing and extending this memo.
    fn materialize_through(
        &mut self,
        state: &TreeTCI2<T>,
        execution: &mut dyn BatchExecution<T>,
        center_site: Option<usize>,
    ) -> TreeTciResult<TreeTN<IdxTensor, usize>>
    where
        T: FullPivLuScalar + tensor4all_core::MatrixLuciScalar + tensor4all_core::TensorElement,
    {
        let (outcome, stats) = {
            let mut cached = CachedExecution::with_borrowed(execution, self.cache_mut());
            let outcome =
                to_treetn_chunked(state, &mut cached, center_site, EVALUATION_CHUNK_POINTS);
            let stats = cached.stats();
            (outcome, stats)
        };
        if matches!(self.slot, MemoSlot::Unbound) && (outcome.is_ok() || stats.requested_points > 0)
        {
            self.slot = MemoSlot::Disabled {
                local_dims: state.local_dims.clone(),
            };
        }
        self.total_requested = self.total_requested.saturating_add(stats.requested_points);
        self.total_evaluated = self.total_evaluated.saturating_add(stats.evaluated_points);
        outcome
    }

    // INVARIANT: This internal dispatch boundary forwards the public
    // `optimize_with_proposer` parameters plus the resolved RNG streams without
    // introducing an artificial parameter wrapper.
    #[allow(clippy::too_many_arguments)]
    fn run_optimize_with_streams<F, P, V, O, E>(
        &mut self,
        state: &mut TreeTCI2<T>,
        mut evaluate: F,
        options: &TreeTciOptions,
        proposer: &P,
        visitor: &V,
        observer: &mut O,
        streams: &mut RandomStreams<'_>,
    ) -> TreeTciResult<TreeTciOptimizationResult>
    where
        T: FullPivLuScalar
            + CommonScalar
            + tensor4all_core::MatrixLuciScalar
            + tensor4all_core::TensorElement
            + crate::globalpivot::ScalarParts,
        F: FnMut(GlobalIndexBatch<'_>) -> std::result::Result<Vec<T>, E>,
        E: Into<anyhow::Error>,
        P: PivotCandidateProposer,
        V: EdgeVisitor,
        O: TreeTciObserver,
    {
        let mut adapted = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<T>> {
            evaluate(batch).map_err(Into::into)
        };
        let mut execution = Compatibility::new(&mut adapted);
        self.optimize_through(
            state,
            &mut execution,
            options,
            proposer,
            visitor,
            observer,
            streams,
        )
    }

    // INVARIANT: as `run_optimize_with_streams`, with the execution resolved.
    #[allow(clippy::too_many_arguments)]
    fn optimize_through<P, V, O>(
        &mut self,
        state: &mut TreeTCI2<T>,
        execution: &mut dyn BatchExecution<T>,
        options: &TreeTciOptions,
        proposer: &P,
        visitor: &V,
        observer: &mut O,
        streams: &mut RandomStreams<'_>,
    ) -> TreeTciResult<TreeTciOptimizationResult>
    where
        T: FullPivLuScalar
            + CommonScalar
            + tensor4all_core::MatrixLuciScalar
            + tensor4all_core::TensorElement
            + crate::globalpivot::ScalarParts,
        P: PivotCandidateProposer,
        V: EdgeVisitor,
        O: TreeTciObserver,
    {
        options.validate()?;
        validate_global_search_starts(options, &state.local_dims)?;
        self.prepare_for_optimize(&state.local_dims, options.evaluation_cache_bytes)?;

        let (outcome, stats) = {
            let mut cached = CachedExecution::with_borrowed(execution, self.cache_mut());
            let outcome = optimize_with_streams(
                state,
                &mut cached,
                options,
                proposer,
                visitor,
                observer,
                streams,
            );
            let stats = cached.stats();
            (outcome, stats)
        };
        self.total_requested = self.total_requested.saturating_add(stats.requested_points);
        self.total_evaluated = self.total_evaluated.saturating_add(stats.evaluated_points);

        let mut result = outcome?;
        result.evaluation = stats;
        Ok(result)
    }
}

/// Check that every point of `points` lies in the index space `local_dims`.
fn check_batch_in_space(points: GlobalIndexBatch<'_>, local_dims: &[usize]) -> TreeTciResult<()> {
    if points.n_sites() != local_dims.len() {
        return Err(TreeTciError::InvalidConfiguration {
            message: format!(
                "batch points have {} sites but the state has {}; pass one coordinate per site",
                points.n_sites(),
                local_dims.len()
            ),
        });
    }
    // An empty site list makes `chunks_exact(0)` panic; such a batch has no coordinates to check.
    if local_dims.is_empty() {
        return Ok(());
    }
    for (index, point) in points.data().chunks_exact(local_dims.len()).enumerate() {
        if let Some((site, (&coordinate, &dimension))) = point
            .iter()
            .zip(local_dims)
            .enumerate()
            .find(|&(_, (&coordinate, &dimension))| coordinate >= dimension)
        {
            return Err(TreeTciError::IndexOutOfBounds {
                message: format!(
                    "batch point {index} has coordinate {coordinate} at site {site}, out of range \
                     for local dimension {dimension}; pass coordinates below each site's dimension"
                ),
            });
        }
    }
    Ok(())
}
