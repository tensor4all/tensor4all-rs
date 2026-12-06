//! Public elementwise Alternating Cross Interpolation sweep APIs.

use crate::global_guard::find_global_pivots;
use crate::scalar::AciScalar;
use crate::validation::{validate_inputs, validate_options};
use crate::{
    AciError, AciOptions, AciResult, AciTermination, ElementwiseBatch, ElementwiseProblem, Result,
};
use rand::SeedableRng;
use tensor4all_simplett::{tensor3_from_data, AbstractTensorTrain, SimpleTensorTrain};

/// Runs batched elementwise ACI over tensor-train inputs.
///
/// This function approximates the pointwise application of `op` to `inputs`.
/// The callback receives batches in column-major input/point layout through
/// [`ElementwiseBatch`] and writes one output value per interpolation point.
/// Forward and backward sweeps alternate until the configured iteration limit
/// is reached or the conservative convergence rule accepts the current ranks
/// and maximum error metric. When [`AciOptions::scale_tolerance`] is enabled
/// (the default), each bond's pivot error is divided by that bond's largest
/// sampled operator-output magnitude from the completed sweep, and the largest
/// normalized value is used; otherwise the pivot errors are compared to
/// [`AciOptions::tolerance`] as an absolute budget. Prefer the normalized
/// default: an absolute tolerance below the accuracy the inputs themselves
/// carry makes the sweep interpolate their approximation error, and the pivot
/// count then rises with the number of sites instead of saturating with the
/// rank of the function.
///
/// When [`AciOptions::enable_global_guard`] is enabled (the default), the
/// local stopping rule is gated by a global pivot search: after every sweep
/// the current solution is sampled against the true operator at global points
/// via floating-zone walks, and any significantly-wrong points are injected
/// into the sweep's frames so the next sweep absorbs them. Convergence is
/// additionally gated on the search finding nothing for
/// [`AciOptions::min_iters`] consecutive sweeps (mirroring the Julia
/// `convergencecriterion`), so a feature the local sweeps cannot see blocks
/// acceptance instead of being silently lost.
///
/// Sweeping also stops once the solution rank has sat at
/// [`AciOptions::max_bond_dim`] for [`AciOptions::min_iters`] consecutive
/// sweeps. At the cap the sweep can no longer add pivots, so the tolerance can
/// never be met and further sweeps only repeat full-rank work. A run that stops
/// this way returns normally with a final entry of [`AciResult::errors`] above
/// [`AciOptions::tolerance`] and [`AciResult::termination`] set to
/// [`AciTermination::RankLimited`]: under a binding `max_bond_dim` that outcome
/// is by design, not a failure.
///
/// For single-site tensor trains there are no bonds to sweep. In that case the
/// operator is evaluated once over all site points, and the returned
/// [`AciResult`] contains empty `ranks` and `errors` histories.
///
/// # Arguments
///
/// * `op` - Batched callback. For each point, write the elementwise output to
///
///   the corresponding entry of the output slice. Return
///   [`AciError::Operator`](crate::AciError::Operator) or another ACI error to
///   stop the sweep.
/// * `inputs` - Non-empty tensor trains with the same length and site
///
///   dimensions. Core dimensions must be positive.
/// * `options` - Sweep limits, tolerance, maximum bond dimension, random seed,
///
///   and optional initial guess. When in doubt, start with
///   [`AciOptions::default`].
///
/// # Returns
///
/// Returns an [`AciResult`] containing the approximating tensor train plus one
/// rank and error sample after each completed sweep.
///
/// # Errors
///
/// Returns [`AciError`](crate::AciError) when options or inputs are invalid,
/// initial guess construction fails, the operator callback fails, or a local
/// matrix-CI update fails, and [`AciError::Backend`](crate::AciError::Backend)
/// when a matrix product of the sweep fails or a run that needs a sweep finds
/// no process-global CPU context (see [`elementwise_batched_with_rng`]).
///
/// # Panics
///
/// This function does not intentionally panic. A panic from the caller-provided
/// `op` callback is not caught.
///
/// # Examples
///
/// ```
/// use tensor4all_aci::{elementwise_batched, AciOptions, ElementwiseBatch};
/// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
///
/// let a = SimpleTensorTrain::<f64>::constant(&[2, 2], 2.0);
/// let b = SimpleTensorTrain::<f64>::constant(&[2, 2], 3.0);
/// let result = elementwise_batched(
///     |batch: ElementwiseBatch<'_, f64>, output: &mut [f64]| {
///         for (point, value) in output.iter_mut().enumerate().take(batch.n_points()) {
///             *value = batch.get(0, point)? * batch.get(1, point)?;
///         }
///         Ok(())
///     },
///     &[a, b],
///     &AciOptions::default(),
/// )
/// .unwrap();
///
/// assert!((result.tensor_train.evaluate(&[0, 0]).unwrap() - 6.0).abs() < 1e-12);
/// assert!((result.tensor_train.evaluate(&[1, 1]).unwrap() - 6.0).abs() < 1e-12);
/// assert_eq!(result.ranks.len(), result.errors.len());
/// ```
pub fn elementwise_batched<T, F>(
    op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: for<'batch> FnMut(ElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    // The seeded high-level path uses an explicitly named RNG and delegates to
    // the caller-owned-stream entry point; one stream serves initialization and
    // every guard search of the run.
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rng_seed);
    elementwise_batched_with_rng(op, inputs, options, &mut rng)
}

/// Elementwise ACI on a caller-owned random stream.
///
/// Same as [`elementwise_batched`], but consumes `rng` for the initial guess and
/// for every global guard search instead of deriving a seed per search, so the
/// caller can reproduce or advance the whole run's randomness.
/// [`AciOptions::rng_seed`] is ignored on this path.
///
/// # Errors
/// Returns [`AciError`](crate::AciError) when options or inputs are invalid,
/// initial guess construction fails, the operator callback fails, or a local
/// matrix-CI update fails. Returns [`AciError::Backend`](crate::AciError::Backend)
/// when a matrix product of the sweep fails, or when a run that needs one (two
/// or more sites, valid inputs and options) finds no process-global CPU
/// context in this build (`tensor4all-core`'s `global-defaults` feature off);
/// use [`elementwise_batched_with_rng_in`] with an explicit context then.
/// Input and option validation and the single-site case come first and need
/// no context.
pub fn elementwise_batched_with_rng<T, F, R>(
    op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
    rng: &mut R,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: for<'batch> FnMut(ElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
    R: rand::Rng + ?Sized,
{
    // Erase the caller's RNG type once so the run below is instantiated once
    // per scalar type instead of once per (scalar, RNG) pair.
    let mut stream: &mut R = rng;
    elementwise_batched_erased(op, inputs, options, &mut stream, RunContext::ProcessGlobal)
}

/// Batched elementwise ACI whose factorizations run in a caller-owned CPU context.
///
/// The same algorithm, options and result as [`elementwise_batched_with_rng`]; what differs is where the ACI
/// numerics run. [`elementwise_batched_with_rng`] runs this same code path on the process-global CPU context; here
/// every MatrixLUCI factorization and every matrix product of the workload (frame updates, batched or not, local
/// input factors and block materialization, solution core updates and global-pivot environments) runs on
/// `context`, and nothing falls back to the process-global context. The caller's own operator is not touched.
///
/// # Errors
///
/// Returns [`crate::AciError::EmptyInputs`] when no input is supplied, [`crate::AciError::LengthMismatch`] or
/// [`crate::AciError::SiteDimMismatch`] for inputs that do not agree on their site dimensions,
/// [`crate::AciError::InvalidOptions`] for invalid options, [`crate::AciError::InvalidInitialGuess`] when the
/// initial guess is degenerate, [`crate::AciError::Operator`] when the caller's operator callback fails,
/// [`crate::AciError::OperatorOutputLength`] when it writes the wrong number of values,
/// [`crate::AciError::MatrixCI`] when a factorization fails - including one the caller's context refuses - and
/// [`crate::AciError::Backend`] when a matrix product fails, for example because `context` refuses the session or
/// its engine rejects the product.
pub fn elementwise_batched_with_rng_in<T, F, R>(
    op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
    rng: &mut R,
    context: &tensor4all_tensorbackend::CpuExecutionContext,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: for<'batch> FnMut(ElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
    R: rand::Rng + ?Sized,
{
    let mut stream: &mut R = rng;
    elementwise_batched_erased(
        op,
        inputs,
        options,
        &mut stream,
        RunContext::Caller(context),
    )
}

/// Where the sweep's numerics run.
///
/// Both variants run the same code path; they differ only in which context it is handed.
enum RunContext<'a> {
    /// The caller's context (`*_in` entries).
    Caller(&'a tensor4all_tensorbackend::CpuExecutionContext),
    /// The process-global context, resolved only once a sweep is actually needed, so validation
    /// errors and the context-free single-site case do not depend on the global route existing.
    ProcessGlobal,
}

fn elementwise_batched_erased<T, F>(
    mut op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
    rng: &mut dyn rand::RngCore,
    run_context: RunContext<'_>,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: for<'batch> FnMut(ElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    validate_options(options)?;
    validate_inputs(inputs)?;

    if inputs[0].len() == 1 {
        return elementwise_batched_one_site(op, inputs);
    }

    let process_global;
    let context = match run_context {
        RunContext::Caller(context) => context,
        RunContext::ProcessGlobal => {
            process_global = crate::matmul::default_context()?;
            &*process_global
        }
    };

    let mut problem =
        ElementwiseProblem::new_with_rng(inputs.to_vec(), options.clone(), rng, context)?;

    let mut ranks = Vec::new();
    let mut errors = Vec::new();
    let mut nglobal_pivots_history = Vec::new();
    let mut termination = AciTermination::MaxIterations;

    for iteration in 0..options.max_iters {
        let forward = iteration % 2 == 0;
        if forward {
            for bond in 0..problem.len() - 1 {
                problem.local_update(bond, true, options, &mut op, context)?;
            }
        } else {
            for bond in (0..problem.len() - 1).rev() {
                problem.local_update(bond, false, options, &mut op, context)?;
            }
        }

        let max_error_metric = max_error_metric(
            &problem.pivot_errors,
            &problem.pivot_scales,
            options.scale_tolerance,
        );
        ranks.push(problem.solution.rank());
        errors.push(max_error_metric);

        // Global pivot search guard: the local criterion only sees
        // bond-local samples, so a feature outside the sampled crosses can be
        // silently lost while the run self-reports convergence. After every
        // sweep, walk random starting points toward large
        // |op - solution| error and inject any significantly-wrong points;
        // convergence is gated on the search finding nothing over the
        // convergence window (see `convergence_criterion_like_julia`). The
        // search is skipped while the rank already sits at `max_bond_dim`:
        // the sweep has no headroom to absorb new pivots, so the guard could
        // only pad the solution beyond the cap it will never be able to
        // sweep back down.
        let rank_capped = options
            .max_bond_dim
            .is_some_and(|cap| problem.solution.rank() >= cap);
        if options.enable_global_guard
            && options.nsearch_global_pivots > 0
            && options.max_nglobal_pivot > 0
            && !rank_capped
        {
            let pivots = find_global_pivots(&mut problem, &mut op, options, rng)?;
            let _added = problem.add_global_pivots(&pivots, context)?;
            nglobal_pivots_history.push(pivots.len());
        } else {
            nglobal_pivots_history.push(0);
        }

        if convergence_criterion_like_julia(
            iteration + 1,
            &ranks,
            &errors,
            &nglobal_pivots_history,
            options.min_iters,
            options.tolerance,
        ) {
            termination = AciTermination::Converged;
            break;
        }

        if rank_is_saturated(&ranks, options.min_iters, options.max_bond_dim) {
            termination = AciTermination::RankLimited;
            break;
        }
    }

    // A guard injection can leave the solution one injection above
    // `max_bond_dim` when the loop exits right after (e.g. `max_iters`
    // expired, or the rank capped below the sweep's headroom). Run one final
    // forward sweep so the returned tensor train respects the cap; this
    // mirrors the final cleanup sweep Julia performs after `addglobalpivots`.
    if let Some(cap) = options.max_bond_dim
        && problem.solution.rank() > cap
    {
        for bond in 0..problem.len() - 1 {
            problem.local_update(bond, true, options, &mut op, context)?;
        }
    }

    Ok(AciResult {
        tensor_train: problem.solution,
        ranks,
        errors,
        nglobal_pivots: nglobal_pivots_history,
        termination,
    })
}

fn elementwise_batched_one_site<T, F>(
    mut op: F,
    inputs: &[SimpleTensorTrain<T>],
) -> Result<AciResult<T>>
where
    T: AciScalar,
    F: for<'batch> FnMut(ElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    let n_inputs = inputs.len();
    let n_points = inputs[0].site_dim(0)?;
    let input_values_len =
        n_inputs
            .checked_mul(n_points)
            .ok_or_else(|| AciError::InvalidOptions {
                message: "one-site batched input size overflowed usize".to_string(),
            })?;
    let mut input_values = vec![T::zero(); input_values_len];
    for point in 0..n_points {
        for input in 0..n_inputs {
            input_values[input + n_inputs * point] = inputs[input].evaluate(&[point])?;
        }
    }

    let batch = ElementwiseBatch::new(&input_values, n_inputs, n_points)?;
    let mut output = vec![T::zero(); n_points];
    op(batch, &mut output)?;

    let core = tensor3_from_data(output, 1, n_points, 1)?;
    Ok(AciResult {
        tensor_train: SimpleTensorTrain::new(vec![core])?,
        ranks: Vec::new(),
        errors: Vec::new(),
        nglobal_pivots: Vec::new(),
        termination: AciTermination::Converged,
    })
}

/// Runs scalar elementwise ACI over tensor-train inputs.
///
/// This convenience wrapper evaluates `op` once per interpolation point. The
/// callback receives one value from each input tensor train in input order and
/// returns the corresponding output value. Use [`elementwise_batched`] when the
/// operator can evaluate many points more efficiently at once or can fail.
///
/// # Arguments
///
/// * `op` - Scalar callback applied to one interpolation point. The input slice
///
///   has length `inputs.len()`.
/// * `inputs` - Non-empty tensor trains with the same length and site
///
///   dimensions. Core dimensions must be positive.
/// * `options` - Sweep limits, tolerance, maximum bond dimension, random seed,
///
///   and optional initial guess.
///
/// # Returns
///
/// Returns an [`AciResult`] containing the approximating tensor train plus
/// sweep-by-sweep rank and error histories.
///
/// # Errors
///
/// Returns [`AciError`](crate::AciError) when options or inputs are invalid,
/// batch extraction fails, initial guess construction fails, or a local
/// matrix-CI update fails, and [`AciError::Backend`](crate::AciError::Backend)
/// when a matrix product of the sweep fails or a run that needs a sweep finds
/// no process-global CPU context (see [`elementwise_batched_with_rng`]).
///
/// # Panics
///
/// This function does not intentionally panic. A panic from the caller-provided
/// `op` callback is not caught.
///
/// # Examples
///
/// ```
/// use tensor4all_aci::{elementwise, AciOptions};
/// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
///
/// let a = SimpleTensorTrain::<f64>::constant(&[2, 2], 2.0);
/// let b = SimpleTensorTrain::<f64>::constant(&[2, 2], 5.0);
/// let result = elementwise(
///     |values| values[0] + values[1],
///     &[a, b],
///     &AciOptions::default(),
/// )
/// .unwrap();
///
/// assert!((result.tensor_train.evaluate(&[0, 0]).unwrap() - 7.0).abs() < 1e-12);
/// assert!((result.tensor_train.evaluate(&[1, 1]).unwrap() - 7.0).abs() < 1e-12);
/// assert_eq!(result.ranks.len(), result.errors.len());
/// ```
pub fn elementwise<T, F>(
    op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: FnMut(&[T]) -> T,
{
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rng_seed);
    elementwise_with_rng(op, inputs, options, &mut rng)
}

/// Pointwise ACI on a caller-owned random stream.
///
/// Same as [`elementwise`] with the randomness of
/// [`elementwise_batched_with_rng`]: it consumes `rng` and ignores
/// [`AciOptions::rng_seed`].
///
/// # Errors
/// Returns [`AciError`](crate::AciError) when options or inputs are invalid,
/// batch extraction fails, initial guess construction fails, or a local
/// matrix-CI update fails, and [`AciError::Backend`](crate::AciError::Backend)
/// when a matrix product of the sweep fails or a run that needs a sweep finds
/// no process-global CPU context (see [`elementwise_batched_with_rng`]).
pub fn elementwise_with_rng<T, F, R>(
    mut op: F,
    inputs: &[SimpleTensorTrain<T>],
    options: &AciOptions<T>,
    rng: &mut R,
) -> Result<AciResult<T>>
where
    T: AciScalar + PartialEq,
    F: FnMut(&[T]) -> T,
    R: rand::Rng + ?Sized,
{
    let mut scratch = Vec::new();
    elementwise_batched_with_rng(
        |batch, output| {
            scratch.clear();
            scratch.reserve(batch.n_inputs());
            for (point, value) in output.iter_mut().enumerate().take(batch.n_points()) {
                scratch.clear();
                for input in 0..batch.n_inputs() {
                    scratch.push(batch.get(input, point)?);
                }
                *value = op(&scratch);
            }
            Ok(())
        },
        inputs,
        options,
        rng,
    )
}

#[cfg(test)]
pub(crate) fn ranks_are_stable(ranks: &[usize], min_iters: usize) -> bool {
    if ranks.is_empty() || min_iters == 0 {
        return min_iters == 0;
    }

    let baseline_index = ranks.len().saturating_sub(min_iters);
    let baseline = ranks[baseline_index];
    ranks[baseline_index..].iter().all(|&rank| rank <= baseline)
}

pub(crate) fn convergence_criterion_like_julia(
    iteration: usize,
    ranks: &[usize],
    errors: &[f64],
    nglobal_pivots: &[usize],
    min_iters: usize,
    tolerance: f64,
) -> bool {
    debug_assert!(iteration > 0);
    debug_assert_eq!(ranks.len(), iteration);
    debug_assert_eq!(errors.len(), iteration);
    debug_assert_eq!(nglobal_pivots.len(), iteration);

    if iteration == 0 || min_iters == 0 {
        return false;
    }
    if iteration < min_iters {
        return false;
    }
    if errors[iteration - 1] > tolerance {
        return false;
    }

    let baseline = ranks[iteration - min_iters];
    if ranks[(iteration - min_iters)..iteration]
        .iter()
        .any(|&rank| rank > baseline)
    {
        return false;
    }

    // The global pivot search must have found nothing over the same window:
    // an iteration that injected pivots has not yet swept them, so its error
    // estimate is stale with respect to those pivots (Julia's
    // `convergencecriterion` `nglobalpivots == 0` disjunct).
    nglobal_pivots[(iteration - min_iters)..iteration]
        .iter()
        .all(|&n| n == 0)
}

/// Reports whether the solution rank has been pinned at `max_bond_dim` long
/// enough that further sweeps cannot reduce the pivot error below tolerance.
///
/// Once the rank reaches the cap the tolerance branch of
/// [`convergence_criterion_like_julia`] can never fire, because the sweep has no
/// remaining freedom to add pivots. Without this exit a capped run burns every
/// remaining sweep at full rank. The dwell of `min_iters` consecutive sweeps at
/// the cap guards against stopping on the sweep where the cap is first reached,
/// when pivot re-selection inside the fixed rank can still improve the error.
///
/// `min_iters == 0` disables the exit, matching
/// [`convergence_criterion_like_julia`], and the default `max_bond_dim` of
/// `None` is unreachable, so unconstrained runs are unaffected.
///
/// This is the `all(lastranks .>= max_bond_dim)` disjunct of the Julia
/// `convergencecriterion` that [`convergence_criterion_like_julia`] otherwise
/// ports, over the same trailing window. `tensor4all-treetci` gained the
/// equivalent exit in its own sweep loop in #575.
pub(crate) fn rank_is_saturated(
    ranks: &[usize],
    min_iters: usize,
    max_bond_dim: Option<usize>,
) -> bool {
    if min_iters == 0 || ranks.len() < min_iters {
        return false;
    }

    max_bond_dim.is_some_and(|cap| {
        ranks[(ranks.len() - min_iters)..]
            .iter()
            .all(|&rank| rank >= cap)
    })
}

pub(crate) fn error_metric(
    max_pivot_error: f64,
    max_sampled_scale: f64,
    scale_tolerance: bool,
) -> f64 {
    if scale_tolerance && max_sampled_scale > 0.0 {
        max_pivot_error / max_sampled_scale
    } else {
        max_pivot_error
    }
}

pub(crate) fn max_error_metric(
    pivot_errors: &[f64],
    pivot_scales: &[f64],
    scale_tolerance: bool,
) -> f64 {
    pivot_errors
        .iter()
        .enumerate()
        .map(|(bond, &error)| {
            let scale = pivot_scales.get(bond).copied().unwrap_or(0.0);
            error_metric(error, scale, scale_tolerance)
        })
        .fold(0.0_f64, f64::max)
}
