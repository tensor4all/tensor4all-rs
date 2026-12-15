use crate::batch::{checked_batch_len, EVALUATION_CHUNK_POINTS};
use crate::error::Result as TreeTciResult;
use crate::evaluation::{BatchExecution, CachedExecution, Compatibility, Explicit, Structured};
use crate::optimize::{with_seeded_streams, RandomStreams};
use crate::{
    materialize::to_treetn_chunked, optimize::optimize_with_streams, AllEdges, GlobalIndexBatch,
    MultiIndex, PivotCandidateProposer, TreeTCI2, TreeTciBatchEvaluator, TreeTciGraph,
    TreeTciObserver, TreeTciOptions, TreeTciTermination,
};
use tensor4all_core::CommonScalar;
use tensor4all_tensorbackend::FullPivLuScalar;
use tensor4all_treetn::interpolation::EvalContext;
use tensor4all_treetn::TreeTN;

/// A materialized tree tensor network with iteration diagnostics and stopping reason.
///
/// Returned by [`crossinterpolate2`] and [`crossinterpolate2_with_rng`].
/// [`crate::TreeTciOptimizationResult`] contains the corresponding diagnostics
/// when optimizing a caller-owned state without materializing the network.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     crossinterpolate2, DefaultProposer, TreeTciGraph, TreeTciOptions, TreeTciTermination,
/// };
///
/// let result = crossinterpolate2::<f64, _, _, _, _>(
///     |batch| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]), vec![2, 2],
///     TreeTciGraph::linear_chain(2)?, vec![vec![0, 0]],
///     TreeTciOptions { seed: Some(0), ..Default::default() }, None, &DefaultProposer, &mut (),
/// )?;
/// assert_eq!(result.termination, TreeTciTermination::Converged);
/// let dense = result.treetn.contract_to_tensor()?;
/// let expected = tensor4all_core::IdxTensor::from_dense(dense.indices().to_vec(), vec![2.0; 4])?;
/// assert!(dense.sub(&expected)?.maxabs()? < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TreeTciRunResult {
    /// The materialized approximation; inspect `termination` before accepting it.
    pub treetn: TreeTN<tensor4all_core::IdxTensor, usize>,
    /// Maximum bond dimension after each completed iteration.
    pub ranks: Vec<usize>,
    /// Maximum sampled bond error per iteration, normalized when requested.
    ///
    /// Has the same length as `ranks`; it is not a full-network residual.
    pub errors: Vec<f64>,
    /// Global pivots found per iteration, with one entry per rank/error entry.
    ///
    /// See [`crate::TreeTciOptimizationResult::nglobal_pivots`] for skipped
    /// searches and discoveries discarded at a local-threshold-floor stop.
    pub nglobal_pivots: Vec<usize>,
    /// The stopping condition evaluated by the optimization loop.
    pub termination: TreeTciTermination,
    /// Factor that the last sweep applied to the local truncation threshold;
    /// see [`crate::TreeTciOptimizationResult::local_threshold_factor`].
    pub local_threshold_factor: f64,
    /// Oracle evaluation and optional memo accounting, including final materialization.
    pub evaluation: crate::TreeTciEvaluationStats,
}

/// Cross interpolate a function on a tree graph and return a `TreeTN`.
///
/// This is the unified entry point for tree tensor cross interpolation.
/// The `evaluate` closure receives batches of multi-indices and must return
/// one scalar per point. Edge candidate matrices and materialized site
/// tensors are split into calls of at most 65,536 points, so the closure
/// must not assume one call per matrix or tensor; see
/// [`GlobalIndexBatch`](crate::GlobalIndexBatch#batch-sizes).
/// The callback may borrow mutable state. With `evaluation_cache_bytes` enabled,
/// it must return a fixed value for each multi-index throughout the call:
/// memoization suppresses repeated calls, including during final materialization.
///
/// The `proposer` controls how pivot candidates are generated. Returns
/// [`TreeTciRunResult`] with the network, iteration histories, and stopping
/// reason; see [`TreeTciTermination`] for its sampled convergence criterion.
///
/// TreeTCI operates on edge bipartitions and requires at least two sites (at
/// least one edge); single-node problems are handled by
/// [`crate::TreeTciInterpolator`].
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     crossinterpolate2, DefaultProposer, GlobalIndexBatch, TreeTciEdge, TreeTciGraph,
///     TreeTciOptions,
/// };
/// use anyhow::Result;
///
/// // Approximate the 2-site identity function f(i, j) = 1 if i==j else 0
/// let graph = TreeTciGraph::new(2, &[TreeTciEdge::new(0, 1)]).unwrap();
/// let local_dims = vec![2, 2];
///
/// let evaluate = |batch: GlobalIndexBatch<'_>| -> Result<Vec<f64>> {
///     let mut values = Vec::with_capacity(batch.n_points());
///     for p in 0..batch.n_points() {
///         let i = batch.get(0, p).unwrap();
///         let j = batch.get(1, p).unwrap();
///         values.push(if i == j { 1.0 } else { 0.0 });
///     }
///     Ok(values)
/// };
///
/// let options = TreeTciOptions {
///     tolerance: 1e-10,
///     max_iter: 10,
///     max_bond_dim: Some(10),
///     scale_tolerance: true,
///     ..Default::default()
/// };
///
/// let proposer = DefaultProposer;
/// let result = crossinterpolate2::<f64, _, _, _, _>(
///     evaluate,
///     local_dims,
///     graph,
///     vec![],
///     options,
///     None,
///     &proposer, &mut (),
/// ).unwrap();
///
/// // The identity on a 2x2 space has rank 2
/// assert_eq!(result.ranks.last().copied(), Some(2));
/// assert_eq!(result.termination, tensor4all_treetci::TreeTciTermination::Converged);
/// // Error should converge to near zero
/// assert!(result.errors.last().copied().unwrap_or(1.0) < 1e-8);
/// ```
#[allow(clippy::too_many_arguments)]
/// # Errors
///
/// Returns [`crate::TreeTciError::InvalidConfiguration`] for invalid options,
/// [`crate::TreeTciError::NonFiniteStart`] or [`crate::TreeTciError::ZeroStart`]
/// when the initial samples are non-finite or all zero, and
/// [`crate::TreeTciError::CacheKey`] when memoization is enabled and the
/// evaluation cache cannot key the index space (before any evaluation).
/// Fewer than two sites, dimension mismatches, other invalid initial pivots,
/// callback failures, and materialization/backend failures return
/// [`crate::TreeTciError::Operation`] with the underlying diagnostic.
///
pub fn crossinterpolate2<T, F, P, O, E>(
    evaluate: F,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
) -> TreeTciResult<TreeTciRunResult>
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
{
    options.validate()?;
    let mut evaluate = evaluate;
    let mut adapted = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<T>> {
        evaluate(batch).map_err(Into::into)
    };
    let mut execution = Compatibility::new(&mut adapted);
    with_seeded_streams(&options, proposer, |streams| {
        crossinterpolate2_with_streams(
            &mut execution,
            local_dims,
            graph,
            initial_pivots,
            &options,
            center_site,
            proposer,
            observer,
            streams,
        )
    })
}

/// Cross interpolate with a structured [`TreeTciBatchEvaluator`] and return a `TreeTN`.
///
/// The same algorithm, options, seeding, stopping rule and materialization as
/// [`crossinterpolate2`]. What differs is how the target is evaluated: every
/// edge candidate matrix and every site tensor with two or more factors is
/// passed to [`TreeTciBatchEvaluator::evaluate_candidates`] as a
/// [`CandidateRequest`](crate::CandidateRequest), and every other batch to
/// [`TreeTciBatchEvaluator::evaluate_points`]. See
/// [`TreeTciBatchEvaluator`] for which requests arrive with the memo on and
/// off. An evaluator that keeps the default `evaluate_candidates` gives a run
/// identical bit for bit to [`crossinterpolate2`] with the same flat function.
///
/// With `evaluation_cache_bytes` enabled the target must return a fixed value
/// for each multi-index throughout the call, as for [`crossinterpolate2`].
///
/// # Errors
///
/// The errors of [`crossinterpolate2`]. An evaluator error is returned as
/// [`crate::TreeTciError::Operation`] with the evaluator's error in its source
/// chain, and a wrong number of returned values is refused with the
/// diagnostic of the flat path.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{
///     crossinterpolate2, crossinterpolate2_with_evaluator, DefaultProposer, GlobalIndexBatch,
///     TreeTciBatchEvaluator, TreeTciGraph, TreeTciOptions,
/// };
///
/// fn f(batch: GlobalIndexBatch<'_>) -> Vec<f64> {
///     (0..batch.n_points())
///         .map(|p| 1.0 + (0..batch.n_sites()).map(|s| batch.get(s, p).unwrap()).sum::<usize>() as f64)
///         .collect()
/// }
/// // Only the flat method: candidate matrices fall back to the same points.
/// struct Flat;
/// impl TreeTciBatchEvaluator<f64> for Flat {
///     type Error = anyhow::Error;
///     fn evaluate_points(&mut self, batch: GlobalIndexBatch<'_>) -> anyhow::Result<Vec<f64>> {
///         Ok(f(batch))
///     }
/// }
///
/// let options = TreeTciOptions { seed: Some(0), ..Default::default() };
/// let structured = crossinterpolate2_with_evaluator::<f64, _, _, _>(
///     &mut Flat, vec![2, 3, 2], TreeTciGraph::linear_chain(3)?, vec![vec![0, 0, 0]],
///     options.clone(), None, &DefaultProposer, &mut (),
/// )?;
/// let flat = crossinterpolate2::<f64, _, _, _, _>(
///     |batch| Ok::<_, anyhow::Error>(f(batch)), vec![2, 3, 2], TreeTciGraph::linear_chain(3)?,
///     vec![vec![0, 0, 0]], options, None, &DefaultProposer, &mut (),
/// )?;
/// assert_eq!(structured.ranks, flat.ranks);
/// assert_eq!(structured.errors, flat.errors);
/// assert_eq!(structured.evaluation, flat.evaluation);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn crossinterpolate2_with_evaluator<T, B, P, O>(
    evaluator: &mut B,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
) -> TreeTciResult<TreeTciRunResult>
where
    T: FullPivLuScalar
        + CommonScalar
        + tensor4all_core::MatrixLuciScalar
        + tensor4all_core::TensorElement
        + crate::globalpivot::ScalarParts,
    B: TreeTciBatchEvaluator<T>,
    P: PivotCandidateProposer,
    O: TreeTciObserver,
{
    options.validate()?;
    let mut execution = Structured::new(evaluator);
    with_seeded_streams(&options, proposer, |streams| {
        crossinterpolate2_with_streams(
            &mut execution,
            local_dims,
            graph,
            initial_pivots,
            &options,
            center_site,
            proposer,
            observer,
            streams,
        )
    })
}

/// Interpolate a tree tensor network with a caller-owned execution context.
///
/// The same algorithm, options, stopping rule and streaming as [`crossinterpolate2`]; what differs is the
/// resource the session-bound stages run in. Without a context they go through the process-global CPU context;
/// with one, every numerical stage of the run - both materializations, the global-pivot readout and factor
/// solves - runs on the caller's context, through entries that consult no process-global context.
///
/// **What the context does and does not cover.** The global-pivot search reads its approximation back through
/// the session's typed cached-evaluator entry, so it neither builds an [`AnyScalar`](tensor4all_core::AnyScalar)
/// nor enters the eager runtime, for grouped messages, narrow scalars and generic layouts alike. Physical
/// tensor publication writes compact host storage, so the returned network stays usable after the context
/// closes and no stage adopts a value into the process-global eager runtime. The caller's own evaluator runs on
/// the calling thread with the context's session available through its [`EvalContext`], and it is never moved
/// onto the context's workers. **A caller on a Rayon worker cannot use this entry point**: the concrete session
/// entry rejects worker threads rather than silently serializing or falling back to the global context, so the
/// run fails typed once a nonzero solve is reached. Call it from a thread that owns its execution, as the scoped
/// and held CPU session entries require.
///
/// # Errors
///
/// Returns [`crate::TreeTciError::InvalidConfiguration`] for invalid options, the
/// start and cache errors of [`crossinterpolate2`] ([`crate::TreeTciError::NonFiniteStart`],
/// [`crate::TreeTciError::ZeroStart`], [`crate::TreeTciError::CacheKey`]), and
/// [`crate::TreeTciError::Operation`] for the dimension mismatches, invalid initial pivots, callback failures
/// and backend failures [`crossinterpolate2`] reports - including the concrete-session entry refusal when a
/// Rayon worker calls this entry point, because neither the optimizer's global-pivot work nor the
/// materialization solve can enter the caller's context there.
///
/// # Examples
///
/// ```
/// use tensor4all_treetci::{crossinterpolate2_in, DefaultProposer, TreeTciGraph, TreeTciOptions};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let result = crossinterpolate2_in::<f64, _, _, _, _>(
///     |batch| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]), vec![2, 2],
///     TreeTciGraph::linear_chain(2)?, vec![vec![0, 0]],
///     TreeTciOptions::default(), None, &DefaultProposer, &mut (), &context,
/// )?;
/// assert_eq!(result.ranks, vec![1; 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn crossinterpolate2_in<T, F, P, O, E>(
    evaluate: F,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
    context: &tensor4all_tensorbackend::CpuExecutionContext,
) -> TreeTciResult<TreeTciRunResult>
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
{
    options.validate()?;
    let mut evaluate = evaluate;
    context
        .with_concrete_session(|session| {
            let mut contextual =
                |batch: GlobalIndexBatch<'_>,
                 _ctx: &mut EvalContext<'_>|
                 -> anyhow::Result<Vec<T>> { evaluate(batch).map_err(Into::into) };
            let mut context = crate::evaluation::serial_context(session);
            let mut execution = Explicit::new(&mut context, &mut contextual);
            with_seeded_streams(&options, proposer, |streams| {
                crossinterpolate2_with_streams(
                    &mut execution,
                    local_dims,
                    graph,
                    initial_pivots,
                    &options,
                    center_site,
                    proposer,
                    observer,
                    streams,
                )
            })
        })
        .map_err(|error| crate::TreeTciError::from(anyhow::Error::new(error)))?
}

/// Interpolate a tree tensor network on a caller-owned random stream and execution context.
///
/// The caller-stream counterpart of [`crossinterpolate2_in`]: the supplied stream drives every global pivot
/// search, and the optimizer's global-pivot work, its readout and the materialization solve run in `context`.
/// The two are independent, so a caller can advance its own randomness across runs while keeping those stages'
/// budget to itself. Physical tensor publication writes compact host storage, so nothing is adopted into the
/// process-global eager runtime.
///
/// # Errors
///
/// Returns [`crate::TreeTciError::InvalidConfiguration`] for invalid options, the
/// start and cache errors of [`crossinterpolate2`], and
/// [`crate::TreeTciError::Operation`] for the same dimension mismatches, invalid initial pivots, callback
/// failures, backend failures and concrete-session entry refusal [`crossinterpolate2_in`] reports.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_treetci::{crossinterpolate2_with_rng_in, DefaultProposer, TreeTciGraph, TreeTciOptions};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let mut rng = ChaCha8Rng::seed_from_u64(0);
/// let result = crossinterpolate2_with_rng_in::<f64, _, _, _, _, _>(
///     |batch| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]), vec![2, 2],
///     TreeTciGraph::linear_chain(2)?, vec![vec![0, 0]],
///     TreeTciOptions::default(), None, &DefaultProposer, &mut (), &mut rng, &context,
/// )?;
/// assert_eq!(result.ranks, vec![1; 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn crossinterpolate2_with_rng_in<T, F, P, R, O, E>(
    evaluate: F,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
    rng: &mut R,
    context: &tensor4all_tensorbackend::CpuExecutionContext,
) -> TreeTciResult<TreeTciRunResult>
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
    let mut stream: &mut R = rng;
    let mut streams = RandomStreams::Shared(&mut stream);
    let mut evaluate = evaluate;
    context
        .with_concrete_session(|session| {
            let mut contextual =
                |batch: GlobalIndexBatch<'_>,
                 _ctx: &mut EvalContext<'_>|
                 -> anyhow::Result<Vec<T>> { evaluate(batch).map_err(Into::into) };
            let mut context = crate::evaluation::serial_context(session);
            let mut execution = Explicit::new(&mut context, &mut contextual);
            crossinterpolate2_with_streams(
                &mut execution,
                local_dims,
                graph,
                initial_pivots,
                &options,
                center_site,
                proposer,
                observer,
                &mut streams,
            )
        })
        .map_err(|error| crate::TreeTciError::from(anyhow::Error::new(error)))?
}

/// Interpolate a tree tensor network on a caller-owned random stream.
///
/// Same as [`crossinterpolate2`], but consumes `rng` for every global pivot
/// search of the run instead of deriving a generator from
/// [`TreeTciOptions::seed`], so the caller can reproduce or advance the run's
/// randomness and share one stream across runs. Candidate generation and
/// global searches both consume the supplied stream directly; proposer seeds
/// and `options.seed` are ignored.
/// Returns [`TreeTciRunResult`] with the network and the same stopping
/// diagnostics as [`crossinterpolate2`].
///
/// # Errors
/// Returns [`TreeTciError::InvalidConfiguration`](crate::TreeTciError::InvalidConfiguration)
/// for invalid options,
/// [`crate::TreeTciError::NonFiniteStart`] or [`crate::TreeTciError::ZeroStart`]
/// when the initial samples are non-finite or all zero, and
/// [`crate::TreeTciError::CacheKey`] when memoization is enabled and the
/// evaluation cache cannot key the index space (before any evaluation).
/// [`TreeTciError::Operation`](crate::TreeTciError::Operation) for fewer than
/// two sites, dimension mismatches, other invalid initial pivots, callback
/// failures, and materialization/backend failures.
///
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_treetci::{
///     crossinterpolate2_with_rng, DefaultProposer, TreeTciGraph,
///     TreeTciOptions, TreeTciTermination,
/// };
///
/// let mut rng = ChaCha8Rng::seed_from_u64(0);
/// let result = crossinterpolate2_with_rng::<f64, _, _, _, _, _>(
///     |batch| Ok::<_, anyhow::Error>(vec![2.0; batch.n_points()]), vec![2, 2],
///     TreeTciGraph::linear_chain(2)?, vec![vec![0, 0]],
///     TreeTciOptions::default(), None, &DefaultProposer, &mut (), &mut rng,
/// )?;
/// assert_eq!(result.termination, TreeTciTermination::Converged);
/// assert_eq!(result.ranks, vec![1; 3]);
/// assert_eq!(result.errors, vec![0.0; 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn crossinterpolate2_with_rng<T, F, P, R, O, E>(
    evaluate: F,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
    rng: &mut R,
) -> TreeTciResult<TreeTciRunResult>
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
    let mut stream: &mut R = rng;
    let mut streams = RandomStreams::Shared(&mut stream);
    let mut evaluate = evaluate;
    let mut adapted = |batch: GlobalIndexBatch<'_>| -> anyhow::Result<Vec<T>> {
        evaluate(batch).map_err(Into::into)
    };
    let mut execution = Compatibility::new(&mut adapted);
    crossinterpolate2_with_streams(
        &mut execution,
        local_dims,
        graph,
        initial_pivots,
        &options,
        center_site,
        proposer,
        observer,
        &mut streams,
    )
}

// INVARIANT: This shared run boundary preserves the eight explicit parameters
// of the public caller-stream entry point without bundling unrelated options.
#[allow(clippy::too_many_arguments)]
fn crossinterpolate2_with_streams<T, P, O>(
    execution: &mut dyn BatchExecution<T>,
    local_dims: Vec<usize>,
    graph: TreeTciGraph,
    initial_pivots: Vec<MultiIndex>,
    options: &TreeTciOptions,
    center_site: Option<usize>,
    proposer: &P,
    observer: &mut O,
    streams: &mut RandomStreams<'_>,
) -> TreeTciResult<TreeTciRunResult>
where
    T: FullPivLuScalar
        + CommonScalar
        + tensor4all_core::MatrixLuciScalar
        + tensor4all_core::TensorElement
        + crate::globalpivot::ScalarParts,
    P: PivotCandidateProposer,
    O: TreeTciObserver,
{
    options.validate()?;
    if !(local_dims.len() == graph.n_sites()) {
        return Err(anyhow::anyhow!(
            "local_dims length {} must match graph site count {}",
            local_dims.len(),
            graph.n_sites()
        )
        .into());
    };

    let pivots = if initial_pivots.is_empty() {
        vec![vec![0; local_dims.len()]]
    } else {
        initial_pivots
    };

    let mut tci = TreeTCI2::<T>::new(local_dims, graph)?;
    tci.validate_global_pivots(&pivots)?;

    let mut evaluator =
        CachedExecution::new(execution, &tci.local_dims, options.evaluation_cache_bytes)?;

    // Evaluate start pivots and apply the shared checked start step.
    let n_sites = tci.local_dims.len();
    let flat_len = checked_batch_len(n_sites, pivots.len())?;
    let mut flat = Vec::with_capacity(flat_len);
    for pivot in &pivots {
        flat.extend_from_slice(pivot);
    }
    let batch = GlobalIndexBatch::new(&flat, n_sites, pivots.len())?;
    let init_vals = evaluator.evaluate_given(batch, "initial evaluator", "pivots")?;
    tci.start(&pivots, &init_vals)?;

    let result = optimize_with_streams(
        &mut tci,
        &mut evaluator,
        options,
        proposer,
        &AllEdges,
        observer,
        streams,
    )?;
    let treetn = to_treetn_chunked(&tci, &mut evaluator, center_site, EVALUATION_CHUNK_POINTS)?;

    Ok(TreeTciRunResult {
        treetn,
        ranks: result.ranks,
        errors: result.errors,
        nglobal_pivots: result.nglobal_pivots,
        termination: result.termination,
        local_threshold_factor: result.local_threshold_factor,
        evaluation: evaluator.stats(),
    })
}
