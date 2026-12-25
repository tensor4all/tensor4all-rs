//! Fourier-specific preparation for the lazy merge-refine scheduler.

use crate::fourier::{
    certified_fourier_cores_on_session, fourier_axis_product_bound, validate_certified_options,
};
use crate::multiaxis_fourier::{
    certified_fourier_operator_on_session, invalid, quantics_fourier_operator_multiaxis_on_session,
};
use crate::{AxisBit, FourierOptions, QuanticsOperator, QuanticsTransformError};
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    collections::{BTreeSet, HashSet},
    convert::Infallible,
    fmt::Debug,
    hash::Hash,
    sync::Mutex,
};
use tensor4all_core::{DynIndex, IndexLike};
use tensor4all_partitionedtreetn::{
    reconstruction::{
        schedule_merge_refine, schedule_merge_refine_on_lanes, schedule_merge_refine_product,
        schedule_merge_refine_product_on_lanes, schedule_merge_refine_uniform_on_lanes, AxisOrder,
        CoordinateGroup, MergeRefineOptions, MergeRefineResult, OperatorApplication, OutputRegion,
        ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
        UniformMergeRefineOptions,
    },
    PartitionedTreeTN, PartitionedTreeTNError, TenferroLanes,
};
use tensor4all_tensorbackend::{explicit::Session, ExecutionEngine};
use tensor4all_treetn::SiteIndexNetwork;

/// Reconstruction accuracy and schedule policy for [`patched_fourier_transform`].
///
/// Unlike [`FourierOptions`], these options govern reconstruction of an already
/// constructed operator. Defaults use relative tolerance `1e-6`, complete input
/// coverage, and an exact full-depth schedule with no rank goal. Exact output
/// cells and intermediate bonds can grow substantially with bit count. Set
/// `merge_refine.merge_policy` to `MergePolicy::RankGoal` for a soft rank goal,
/// or `MergePolicy::Tolerance` to select ranks from the global allowance.
/// Neither policy overrides the error allowance or resource limits.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{PatchedFourierOptions, MergePolicy};
/// let options = PatchedFourierOptions::<usize>::default();
/// assert_eq!(options.tolerance.rtol, 1e-6);
/// assert_eq!(options.merge_refine.merge_policy, MergePolicy::Exact);
/// assert!(options.merge_refine.coordinate_groups.is_none());
/// ```
#[derive(Debug, Clone)]
pub struct PatchedFourierOptions<V> {
    /// L2 reconstruction allowance `max(atol, rtol * reference_scale)`.
    /// Excludes operator construction error and backend roundoff.
    pub tolerance: ReconstructionTolerance,
    /// Scheduler controls, including coverage, output regions/depth, rank goal
    /// and work/term limits. Leave `coordinate_groups` unset: axes determine it,
    /// one coordinate group per element of `axes`. Because of that, an
    /// `output_regions` selection on a multi-axis transform must use
    /// `OutputRegion::per_axis` with one `(depth, prefix)` pair per axis;
    /// `OutputRegion::new` describes a single axis and is rejected there.
    /// With `MergePolicy::Exact` and the default exact `application`, no
    /// approximation is made. `Tolerance` compresses without a rank goal. `merge_refine.application` also selects a
    /// measured or a certified truncating application of the operator.
    pub merge_refine: MergeRefineOptions<V>,
}

impl<V> Default for PatchedFourierOptions<V> {
    fn default() -> Self {
        Self {
            tolerance: ReconstructionTolerance::default(),
            merge_refine: MergeRefineOptions::default(),
        }
    }
}

/// Certified error bounds for the normalized Fourier operators that
/// [`patched_fourier_transform`] builds on the explicit isometric path
/// ([`OperatorApplication::Isometric`] with a positive `defect`), one axis per
/// entry of `bits_per_axis`.
///
/// Returned by [`fourier_operator_error_bound`]. All values bound the
/// constructed operator against the normalized DFT **on the same grid**. They
/// do not include discretization error: a small value says the operator is
/// accurate on `2^R` points, not that `2^R` points resolve the transformed
/// function. The `R` that does depends on the function; for a Fermi-surface
/// problem it grows as the temperature falls.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FourierOperatorErrorBound {
    /// `eps_i >= ||A_i - F_i||_2` for axis `i`: the constructed one-axis
    /// operator against the unitary DFT on `2^(bits_per_axis[i])` points.
    pub axis_eps: Vec<f64>,
    /// `max_i eta_i` with `eta_i = 2 eps_i + eps_i^2 >= ||A_i^H A_i - I||_2`.
    ///
    /// Pass it to
    /// [`OperatorApplication::isometric_with_defect`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_with_defect)
    /// to have [`patched_fourier_transform`] charge the proved defect: with a
    /// positive caller `defect` it charges every axis factor the larger of the
    /// two. [`OperatorApplication::isometric_measured`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_measured)
    /// with the same defect builds the same operators but charges each leaf
    /// its measured `||A x - y||` and uses the defect only for the
    /// amplification between axis factors.
    /// [`OperatorApplication::isometric`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric)
    /// (`defect = 0`) charges nothing. Taking the maximum over axes is a
    /// deliberate, conservative collapse: each factor is charged the largest
    /// factor's defect, so that the scheduler needs one number. Per-factor
    /// defects remain possible later.
    pub defect: f64,
    /// `prod_i (1 + eps_i) - 1 >= ||⊗A_i - ⊗F_i||_2`: the distance of the
    /// whole constructed transform from the exact multi-axis DFT on the grid.
    ///
    /// This is a separate value. It is **not** part of `report().error_bound`,
    /// which bounds reconstruction of the constructed operator; the distance
    /// of the computed result from the exact DFT of the input `x` is at most
    /// `error_bound + approximation_error * ||x||`.
    pub approximation_error: f64,
}

/// Certified error bounds for the operators [`patched_fourier_transform`]
/// applies on the explicit isometric path, for axes of `bits_per_axis` bits
/// with `options`.
///
/// This is the entry point for a proved Fourier defect. The default
/// [`OperatorApplication::isometric`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric)
/// charges none, so its `report().error_bound` excludes it; pass
/// [`FourierOperatorErrorBound::defect`] to
/// [`OperatorApplication::isometric_with_defect`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_with_defect)
/// to include it, or to
/// [`OperatorApplication::isometric_measured`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_measured),
/// which measures `||A x||^2` per leaf instead and uses the defect only for
/// the amplification between axis factors. The operators are built on `exec` exactly as the transform
/// builds them on that path on the same engine, so the values match the
/// defect it charges. Each `eps_i`
/// is proved, not sampled. The proof assumes IEEE binary64 arithmetic and
/// that the platform `cos` and `sin` err by at most `4u = 2^-51`. Rust does
/// not promise the latter, so every value the cores use is checked exactly
/// against the true function, and a value that misses is an error, not a
/// weaker bound. Chen and Lindsey (arXiv:2404.03182) prove only an
/// entrywise bound for the interpolant; the conversion to the operator 2-norm
/// (a factor `sqrt(2^R)`), the rounding analysis and the bound on the LU
/// compression are ours. The derivation is in
/// `docs/design/fourier-mpo-error-bound.md`. The values grow with `R`: with the
/// default options `eps` is about `2.2e-11` at `R = 10` and `1.4e-9` at
/// `R = 20`, and it stays below `1e-3` up to about `R = 56`.
///
/// # Errors
///
/// [`QuanticsTransformError::InvalidConfiguration`] for invalid options,
/// `options.normalize == false`, an axis with fewer than two bits, an axis
/// whose bound cannot be certified (from `R = 260` bits the unnormalized Gram
/// environments of the proof overflow `f64`, while `eps` itself is still only
/// about `1.7e28` at `R = 259`, the largest certified size), or axes whose
/// finite bounds combine to a value that is not
/// finite (for example twelve axes of 250 bits: each `eps_i` is about `7e26`,
/// and `prod_i (1 + eps_i) - 1` overflows); [`QuanticsTransformError::InaccurateTrigonometry`] when the
/// platform `cos` or `sin` misses `4u` at an argument the cores use;
/// [`QuanticsTransformError::Reconstruction`] for a device engine.
///
/// # Examples
/// ```
/// use tensor4all_quanticstransform::{fourier_operator_error_bound, FourierOptions};
/// use tensor4all_tensorbackend::CpuEngine;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bound = fourier_operator_error_bound(
///     &[6, 4], &FourierOptions::forward(), &mut CpuEngine::serial())?;
/// assert_eq!(bound.axis_eps.len(), 2);
/// let largest = bound.axis_eps.iter().copied().fold(0.0, f64::max);
/// assert!(largest < 1e-10);
/// assert!(bound.defect >= 2.0 * largest);
/// assert!(bound.approximation_error >= bound.axis_eps.iter().sum::<f64>());
/// # Ok(())
/// # }
/// ```
pub fn fourier_operator_error_bound(
    bits_per_axis: &[usize],
    options: &FourierOptions,
    exec: &mut dyn ExecutionEngine,
) -> Result<FourierOperatorErrorBound, QuanticsTransformError> {
    // Before the axis loop, so that an empty product (the identity) still
    // rejects options no axis could be certified with.
    validate_certified_options(options)?;
    if exec.target().allocation_domain().is_some() {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "fourier_operator_error_bound",
            reason: "requires a host execution engine",
        }
        .into());
    }
    let mut session = Session::new(exec);
    // Axes of equal length share one certificate.
    let mut by_bits = FxHashMap::default();
    let mut axis_eps = Vec::with_capacity(bits_per_axis.len());
    for (axis, &bits) in bits_per_axis.iter().enumerate() {
        let eps = match by_bits.get(&bits) {
            Some(&eps) => eps,
            None => {
                let eps = certified_fourier_cores_on_session(bits, options, &mut session)
                    .map_err(|error| axis_bound_error(axis, error))?
                    .bound
                    .eps;
                by_bits.insert(bits, eps);
                eps
            }
        };
        axis_eps.push(eps);
    }
    let (defect, approximation_error) = fourier_axis_product_bound(&axis_eps);
    // Every eps_i is finite, but their combination can still overflow.
    if !(defect.is_finite() && approximation_error.is_finite()) {
        return Err(QuanticsTransformError::InvalidConfiguration {
            message: format!(
                "no certified Fourier error bound for axes of {bits_per_axis:?} bits: \
                 the combined bound overflows (max_i eta_i = {defect:e}, \
                 prod_i (1 + eps_i) - 1 = {approximation_error:e}); \
                 OperatorApplication::Certified does not need one"
            ),
        });
    }
    Ok(FourierOperatorErrorBound {
        axis_eps,
        defect,
        approximation_error,
    })
}

/// Name the axis whose bound could not be certified.
fn axis_bound_error(axis: usize, error: QuanticsTransformError) -> QuanticsTransformError {
    match error {
        QuanticsTransformError::InvalidConfiguration { message } => {
            QuanticsTransformError::InvalidConfiguration {
                message: format!(
                    "no certified Fourier error bound for axis {axis}: {message}; \
                     OperatorApplication::Certified does not need one"
                ),
            }
        }
        other => other,
    }
}

/// Build the certified one-axis operators for `axis_layouts` and the defect
/// to charge: the larger of the caller's finite, positive `defect` and
/// `max_i eta_i`.
fn certified_isometric_operators(
    axis_layouts: &[Vec<AxisBit>],
    options: &FourierOptions,
    caller_defect: f64,
    session: &mut Session<'_>,
) -> Result<(Vec<crate::QuanticsOperator>, f64), QuanticsTransformError> {
    let mut operators = Vec::with_capacity(axis_layouts.len());
    let mut eps = Vec::with_capacity(axis_layouts.len());
    for (axis, layout) in axis_layouts.iter().enumerate() {
        let (operator, bound) = certified_fourier_operator_on_session(layout, options, session)
            .map_err(|error| axis_bound_error(axis, error))?;
        operators.push(operator);
        eps.push(bound.eps);
    }
    let (defect, _) = fourier_axis_product_bound(&eps);
    if !defect.is_finite() {
        return Err(invalid(
            "the certified Fourier isometry defect overflows; use OperatorApplication::Certified",
        ));
    }
    // The caller only reaches here with a finite, positive defect.
    Ok((operators, defect.max(caller_defect)))
}

/// Transform selected quantics axes while retaining lazy output-region terms.
///
/// `axes[a]` lists the full binary state indices of axis `a` in MSB-first input
/// order, with at least two bits. All indices must be distinct and lie on one
/// path of the state's topology; spectators, including those on selected nodes,
/// keep their identities. `center` must name an existing state node.
/// [`PartitionedTreeTN`] validates that all patches share the same named topology,
/// full site-index placement and dimensions at construction and mutation. The
/// front end therefore reads this common topology from any one patch.
///
/// The front end derives physical path order and coordinate groups, builds the
/// per-axis operators specified by `options` and delegates to the merge-refine
/// scheduler. A normalized multi-axis transform with certified or isometric
/// application applies those operators sequentially to each patch, sharing its
/// allowance across axes. Other applications construct their exact layout
/// product (see
/// [`quantics_fourier_operator_multiaxis`](crate::quantics_fourier_operator_multiaxis)).
/// It never globally sums patches.
/// The caller's host engine `exec` computes the input scale, constructs the
/// operator, and drives the entire schedule; the process-global backend is
/// never entered. The state must contain untracked tensors. All merge policies
/// are supported, and the scheduler's
/// [`schedule_merge_refine`] entry lists the supported application methods.
/// A region can retain several terms, so `into_partition()` can fail. Requested
/// `output_regions` select intersecting schedule cells, which can be coarser
/// than the request. The front end derives one coordinate group per element of
/// `axes`, so a selection on a multi-axis transform needs
/// `OutputRegion::per_axis` with one `(depth, prefix)` pair per axis. See
/// [`MergeRefineOptions`] for limits and coverage contracts.
///
/// With `MergePolicy::Tolerance`, executing the full input-merge depth
/// (`output_depth: None`) leaves one term in every nonempty region, even when
/// output splitting stops earlier. An explicit shorter depth can retain several
/// terms. The depth is a level limit, not a requested uniform output layout.
/// For a shared layout, convert with `into_partition()` and call
/// [`PartitionedTreeTN::refine_to`] with projectors that cover the retained
/// output and refine all its existing restrictions, including spectators.
/// Refinement adds no truncation error, but it cannot coarsen existing patches
/// or restore regions dropped within the allowance. Use
/// [`PartitionedTreeTN::common_refinement`] to align differing adaptive layouts
/// when their resulting shared layout need not be fixed in advance.
///
/// Each axis's output bits occupy its input indices in reversed significance.
/// To undo a normalized forward transform, reverse **each axis's index vector**
/// and use [`FourierOptions::inverse`]. Without normalization, the round trip
/// instead multiplies by the product of the axis lengths (`2^total_bits`).
///
/// `options.normalize` selects the scheduler's unitary scaling convention.
/// `report().error_bound` covers reconstruction of the constructed operator;
/// it excludes its Fourier approximation error and floating-point roundoff.
/// Sequential certified application bounds each constructed axis factor's
/// spectral norm `M_k >= ||A_k||_2`, propagates earlier pass errors through
/// all later factors (`W_k = prod_{j > k} M_j`), and allocates pass budgets in
/// final-output units. When a tight factor bound cannot be obtained within
/// memory limits or amplification makes a pass budget unreachable, the front
/// end falls back to the single fused operator.
/// [`OperatorApplication::Isometric`] requires `options.normalize` and never
/// falls back to the fused operator: each pass error is measured from the fit
/// overlap.
///
/// **The default `report().error_bound` does not include the proved Fourier
/// defect.** Under
/// [`OperatorApplication::isometric`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric)
/// (`defect = 0`) it excludes how far each constructed axis operator is from
/// an isometry. To include it, take the explicit path: compute
/// [`fourier_operator_error_bound`] and pass its `defect` to
/// [`OperatorApplication::isometric_with_defect`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_with_defect).
/// The rule for the caller's `defect` is:
///
/// - `defect = 0`: nothing more is charged, the operators are built as
///   without the bound, and no axis is refused for want of a certificate;
/// - finite `defect > 0`: each axis operator is built from cores with a
///   certified bound `eps_i >= ||A_i - F_i||_2`, and every factor is charged
///   `max(defect, max_i (2 eps_i + eps_i^2))`. The maximum over axes is a
///   deliberate, conservative collapse to the one defect the scheduler takes.
///   If an axis's bound cannot be certified (its bits are not monotone along
///   the path, so the operator would need site swaps the proof does not
///   cover, or, from `R = 260` bits, the proof's unnormalized Gram
///   environments overflow `f64`), the transform returns
///   [`QuanticsTransformError::InvalidConfiguration`] rather than charging
///   less, and if the platform `cos` or `sin` misses the `4u` accuracy the
///   proof assumes at an argument the cores use (checked exactly), it returns
///   [`QuanticsTransformError::InaccurateTrigonometry`];
///   [`OperatorApplication::Certified`] needs no such bound;
/// - NaN, negative or infinite `defect`: rejected, as for any operator.
///
/// On the explicit path `report().error_bound` is a proved bound for the
/// constructed operator up to backend roundoff. It costs accuracy: the charge
/// is `sqrt(m^2 + defect ||x||^2)` per leaf, so a proved defect of `1e-10`
/// already costs about `1e-5 ||x||` per leaf, and a split that passes with
/// `defect = 0` can fail with
/// [`IsometricBudgetUnreachable`](tensor4all_partitionedtreetn::PartitionedTreeTNError::IsometricBudgetUnreachable).
/// [`OperatorApplication::isometric_measured`](tensor4all_partitionedtreetn::reconstruction::OperatorApplication::isometric_measured)
/// with the same positive `defect` avoids that cost: the same certified
/// operators are built, but every leaf and pass measures `||A x||^2` and is
/// charged `||A x - y||` itself, with no defect term. The defect then only
/// bounds the amplification `sqrt(1 + defect)` of earlier pass errors by the
/// later axis factors, and `report().error_bound` is again a proved bound for
/// the constructed operator up to backend roundoff. With `defect = 0` the
/// measured charge is exact per pass but the amplification is taken as 1.
/// The measurement costs one more sweep over `<x|A^H A|x>` per leaf and pass;
/// a leaf whose sweep would exceed its memory limit is charged the defect
/// term instead.
/// The operator's distance from the exact DFT, `prod_i (1 + eps_i) - 1`, is
/// reported separately by [`fourier_operator_error_bound`] and is never part
/// of `error_bound`. Neither value covers discretization: they compare with
/// the DFT on the same `2^R`-point grid, whatever resolution the function
/// needs.
/// `options.max_bond_dim` limits per-axis construction, not exact layout
/// restructuring. Outside the isometric path no exact-DFT error bound is
/// promised.
/// Tolerance-driven merges do not impose a hard peak-memory ceiling: the default
/// leaf application is exact (for the uniform scheduler, Stage 0 leaf
/// application is exact when `uniform.truncation` is
/// `TruncationOptions::default()`), and candidates can still have large
/// transient bonds.
///
/// # Input partition
///
/// Each patch fixes a contiguous most-significant prefix of every selected axis
/// and leaves its trailing bits free. Spectator constraints may differ between
/// patches. The scheduler constructs disjoint spectator cells, using a bounded
/// common grid only when constraints overlap, and checks selected-coordinate
/// coverage in each represented cell. It applies the operator once per original
/// patch and then restricts the images exactly; output regions and terms keep
/// the spectator constraints. Refinement can increase the live item count, so the
/// grid and refined leaf count are checked against `merge_refine.max_work_items`
/// and `max_terms` before tensor operations. Raise those limits or limit the
/// producer's patch order to selected indices if this refinement is too large.
///
/// # Errors
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for empty/short
/// axes, duplicate/unknown/nonbinary indices, a missing center, an empty state,
/// branching selections, caller-supplied coordinate groups, or, on the
/// explicit isometric path (a positive `defect`), an axis whose Fourier bound
/// cannot be certified; [`QuanticsTransformError::InaccurateTrigonometry`] on
/// that path when the platform `cos` or `sin` misses the accuracy the bound
/// assumes; and [`QuanticsTransformError::Reconstruction`] for a device engine
/// or tracked tensors. Construction and
/// restructuring failures retain their operation source; scheduler validation,
/// coverage, derived-region (`PartitionedTreeTNError::DerivedRegion`), resource and backend failures are preserved by
/// [`QuanticsTransformError::Reconstruction`], including repair guidance and
/// refusal of spectator refinement above the work/term limits.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::TreeTN;
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
/// use tensor4all_quanticstransform::{patched_fourier_transform, FourierOptions, MergePolicy, PatchedFourierOptions};
/// use tensor4all_tensorbackend::CpuEngine;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut engine = CpuEngine::serial();
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// // Both selected bits share a named node. Flat payloads are column-major.
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![1.0; 4])?], vec!["site"])?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut policy = PatchedFourierOptions::default();
/// policy.merge_refine.merge_policy = MergePolicy::RankGoal(4_usize.try_into()?);
/// policy.merge_refine.output_depth = Some(2);
/// let result = patched_fourier_transform(&state, &"site", &[bits],
///     FourierOptions::forward(), &policy, &mut engine)?;
/// // A normalized four-point DFT maps the constant function to 2 at zero.
/// let partition = result.into_partition()?;
/// assert!((partition.norm()? - 2.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub fn patched_fourier_transform<V>(
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
    patched: &PatchedFourierOptions<V>,
    exec: &mut dyn ExecutionEngine,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if exec.target().allocation_domain().is_some() {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patched_fourier_transform",
            reason: "requires a host execution engine",
        }
        .into());
    }
    patched_fourier_transform_with_execution(
        state,
        center,
        axes,
        options,
        patched,
        &mut FourierExecution::Engine(exec),
    )
}

enum FourierExecution<'a> {
    Engine(&'a mut dyn ExecutionEngine),
    Lanes(&'a mut TenferroLanes),
}

impl FourierExecution<'_> {
    fn with_engine<T: Send>(
        &mut self,
        f: impl FnOnce(&mut dyn ExecutionEngine) -> Result<T, QuanticsTransformError> + Send,
    ) -> Result<T, QuanticsTransformError> {
        match self {
            Self::Engine(exec) => f(*exec),
            Self::Lanes(lanes) => {
                let f = Mutex::new(Some(f));
                let mut results = hataori::map_in_lanes(*lanes, vec![()], |(), engine| {
                    tensor4all_tensorbackend::with_lane_scope(|| {
                        let result = f
                            .lock()
                            .map_err(|_| PartitionedTreeTNError::LaneFanOut {
                                message: "the single-lane callback lock was poisoned".to_string(),
                            })
                            .and_then(|mut slot| {
                                slot.take()
                                    .ok_or_else(|| PartitionedTreeTNError::LaneFanOut {
                                        message:
                                            "the single-lane callback was invoked more than once"
                                                .to_string(),
                                    })
                            });
                        Ok::<_, Infallible>(match result {
                            Ok(run) => run(engine),
                            Err(error) => Err(error.into()),
                        })
                    })
                })
                .map_err(|error| QuanticsTransformError::Operation {
                    source: anyhow::Error::from(error),
                })?;
                results
                    .pop()
                    .ok_or_else(|| QuanticsTransformError::Operation {
                        source: anyhow::anyhow!("the single-lane callback produced no output"),
                    })?
            }
        }
    }
}

fn patched_fourier_transform_with_execution<V>(
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
    patched: &PatchedFourierOptions<V>,
    execution: &mut FourierExecution<'_>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (selection, layout) = patched_path_layout(state, center, axes, &patched.merge_refine)?;
    let isometric = matches!(
        patched.merge_refine.application,
        OperatorApplication::Isometric { .. }
    );
    // The proved defect is charged only on the explicit path: a finite,
    // positive caller defect. `defect = 0` (as from `isometric()`) and invalid
    // values build the operators as before, and the scheduler still rejects
    // invalid values.
    let certified_defect = match patched.merge_refine.application {
        OperatorApplication::Isometric { defect, .. } if defect.is_finite() && defect > 0.0 => {
            Some(defect)
        }
        _ => None,
    };
    if isometric && !options.normalize {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patched_fourier_transform",
            reason:
                "OperatorApplication::Isometric requires a normalized (unitary) Fourier transform",
        }
        .into());
    }
    let preimage =
        execution.with_engine(|exec| Ok(ReconstructionTarget::from_partition(state, exec)?))?;
    let mut schedule = patched.merge_refine.clone();
    schedule.coordinate_groups = Some(axes.iter().cloned().map(CoordinateGroup::new).collect());
    let certified_memory_limit = match schedule.application {
        OperatorApplication::Certified { memory_limit, .. } => Some(memory_limit),
        _ => None,
    };
    if axes.len() >= 2 && options.normalize && (isometric || certified_memory_limit.is_some()) {
        let (axis_selections, axis_layouts) =
            split_axis_selections_and_layouts(&selection, &layout, axes.len());
        let operators = if let Some(caller_defect) = certified_defect {
            let (operators, defect) = execution.with_engine(|exec| {
                certified_isometric_operators(
                    &axis_layouts,
                    &options,
                    caller_defect,
                    &mut Session::new(exec),
                )
            })?;
            charge_defect(&mut schedule, defect);
            operators
        } else {
            execution.with_engine(|exec| {
                let mut session = Session::new(exec);
                axis_layouts
                    .iter()
                    .map(|axis_layout| {
                        quantics_fourier_operator_multiaxis_on_session(
                            axis_layout,
                            options.clone(),
                            &mut session,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            })?
        };
        // Only take the sequential route when the defect bound for every later
        // factor fits comfortably within the defect budget (~512 MiB for chain
        // defect contraction) or the caller set a tighter memory limit that
        // should still fire normally.
        // An isometric product needs no factor bounds.
        let economical_bounds = certified_memory_limit.is_none_or(|memory_limit| {
            memory_limit < (512 << 20)
                || operators[1..]
                    .iter()
                    .zip(&axis_layouts[1..])
                    .all(|(operator, axis_layout)| {
                        let b = operator.mpo().link_dims().into_iter().max().unwrap_or(1) as u128;
                        let b2 = b.saturating_mul(b).saturating_add(1);
                        let est = (axis_layout.len() as u128)
                            .saturating_mul(128)
                            .saturating_mul(b2.saturating_mul(b2));
                        est <= (512 << 20)
                    })
        });
        if economical_bounds {
            let factors: Vec<_> = operators
                .iter()
                .zip(&axis_selections)
                .map(|(operator, indices)| (operator, indices.as_slice()))
                .collect();
            let subset = SubsetOperatorOptions {
                unitary: options.normalize,
            };
            let result = match &mut *execution {
                FourierExecution::Engine(exec) => schedule_merge_refine_product(
                    &preimage,
                    center,
                    &factors,
                    &selection,
                    &subset,
                    patched.tolerance,
                    &schedule,
                    *exec,
                ),
                FourierExecution::Lanes(lanes) => schedule_merge_refine_product_on_lanes(
                    lanes,
                    &preimage,
                    center,
                    &factors,
                    &selection,
                    &subset,
                    patched.tolerance,
                    &schedule,
                ),
            };
            match result {
                Ok(result) => return Ok(result),
                // Only a certified product falls back to the fused operator.
                Err(PartitionedTreeTNError::InvalidOptions { .. }) if !isometric => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    let operator = match certified_defect {
        // A multi-axis isometric transform has returned above, so this is one
        // axis.
        Some(caller_defect) => {
            let (mut operators, defect) = execution.with_engine(|exec| {
                certified_isometric_operators(
                    std::slice::from_ref(&layout),
                    &options,
                    caller_defect,
                    &mut Session::new(exec),
                )
            })?;
            charge_defect(&mut schedule, defect);
            operators
                .pop()
                .ok_or_else(|| invalid("the certified Fourier construction returned no operator"))?
        }
        None => execution.with_engine(|exec| {
            quantics_fourier_operator_multiaxis_on_session(
                &layout,
                options.clone(),
                &mut Session::new(exec),
            )
        })?,
    };
    let subset = SubsetOperatorOptions {
        unitary: options.normalize,
    };
    let result = match execution {
        FourierExecution::Engine(exec) => schedule_merge_refine(
            &preimage,
            center,
            &operator,
            &selection,
            &subset,
            patched.tolerance,
            &schedule,
            *exec,
        ),
        FourierExecution::Lanes(lanes) => schedule_merge_refine_on_lanes(
            lanes,
            &preimage,
            center,
            &operator,
            &selection,
            &subset,
            patched.tolerance,
            &schedule,
        ),
    };
    Ok(result?)
}

/// Set the isometric application's defect to `defect`.
fn charge_defect<V>(schedule: &mut MergeRefineOptions<V>, defect: f64) {
    if let OperatorApplication::Isometric {
        defect: charged, ..
    } = &mut schedule.application
    {
        *charged = defect;
    }
}

/// Transform selected quantics axes with leaf applications on caller-owned CPU lanes.
///
/// This is the lane counterpart of [`patched_fourier_transform`]. It uses the
/// same fused or sequential certified operator path, accumulates errors in
/// canonical order, and performs subsequent merge-refine levels serially. A
/// single lane runs the serial path. With multiple serial CPU lanes, tensors,
/// error bounds, and counters are bit-identical across lane counts on the same
/// host and build. [`MergeRefineOptions::max_parallel_leaf_applications`] bounds
/// simultaneous leaf applications; certified memory limits apply per leaf.
///
/// # Errors
///
/// Returns [`QuanticsTransformError::Reconstruction`] for non-serial engines
/// in a multi-lane executor or a scheduler lane failure, and
/// [`QuanticsTransformError::Operation`] if lane execution fails during setup.
/// Also returns the errors documented by [`patched_fourier_transform`].
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::TreeTN;
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN, TenferroLanes};
/// use tensor4all_quanticstransform::{patched_fourier_transform_on_lanes, FourierOptions, PatchedFourierOptions};
/// use tensor4all_tensorbackend::CpuEngine;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![1.0; 4])?], vec!["site"])?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let result = patched_fourier_transform_on_lanes(&mut lanes, &state, &"site", &[bits],
///     FourierOptions::forward(), &PatchedFourierOptions::default())?;
/// assert_eq!(result.report().applied_operator_count, 1);
/// assert!((result.into_partition()?.norm()? - 2.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub fn patched_fourier_transform_on_lanes<V>(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
    patched: &PatchedFourierOptions<V>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let one_lane = lanes.lane_count() == 1;
    if one_lane {
        let mut execution = FourierExecution::Lanes(lanes);
        return execution.with_engine(|exec| {
            patched_fourier_transform(state, center, axes, options, patched, exec)
        });
    }
    patched_fourier_transform_with_execution(
        state,
        center,
        axes,
        options,
        patched,
        &mut FourierExecution::Lanes(lanes),
    )
}

/// Transform selected quantics axes using the fixed-output-layout uniform
/// butterfly schedule (serial path).
///
/// Mirrors [`patched_fourier_transform`] for axis validation and multi-axis
/// operator construction, delegating to
/// [`patched_fourier_transform_uniform_on_lanes`] on a single serial lane.
/// Every level deterministically drops one input bit and fixes one output bit
/// per active axis (filtered by `uniform.merge_refine.output_regions` or
/// `uniform.output_regions_by_spectator` when set), so no adaptive split
/// probes or unsplit baselines are constructed (`stopped_regions == 0`). The returned `report().error_bound` tracks only
/// the accumulated butterfly merge-level truncation error (`0.0` when no
/// butterfly truncation runs or when `uniform.compute_error_bound` is `false`)
/// and does not include unmeasured Stage 0 leaf operator application truncation
/// (so it can be `0.0` at `output_depth = Some(0)` even when Stage 0
/// truncates).
///
/// Leave `uniform.merge_refine.coordinate_groups` unset: the front end derives
/// one [`CoordinateGroup`] per element of `axes`. For parallel lane execution,
/// use [`patched_fourier_transform_uniform_on_lanes`].
///
/// The uniform schedule supports `OperatorApplication::Exact` and
/// `OperatorApplication::Certified` only. `OperatorApplication::Isometric`,
/// with or without a defect, is rejected with
/// [`PartitionedTreeTNError::InvalidOptions`], so this entry has no path that
/// charges the proved Fourier defect of [`fourier_operator_error_bound`]; use
/// [`patched_fourier_transform`] for that.
///
/// Setting `uniform.axis_order = AxisOrder::Sequential` applies one per-axis
/// uniform schedule at a time in the order of `axes` on a multi-axis
/// selection, treating the remaining axes as spectators during each pass.
/// Under `AxisOrder::Sequential`:
/// - `OperatorApplication::Certified` is not supported and is rejected up front
///   with [`PartitionedTreeTNError::InvalidOptions`] (use `AxisOrder::Fused`
///   for certified uniform application, or `OperatorApplication::Exact` with
///   `AxisOrder::Sequential`).
/// - Under multi-axis `AxisOrder::Sequential`, `report().error_bound`
///   accumulates per-pass butterfly merge truncation error across passes
///   (scaled by remaining axis amplification when `!options.normalize`),
///   excluding unmeasured Stage 0 leaf truncation on each pass;
///   `application_error_bound` (`None` when Stage 0 truncates unmeasured on the
///   final pass, `Some(0.0)` otherwise),
///   `application_error_bound.unwrap_or(0.0) + Σ levels[*].error_bound`, and
///   other [`MergeRefineReport`](crate::MergeRefineReport) counters (including
///   `max_transient_bond_dim`) reflect the final pass only and need not equal
///   the accumulated `error_bound`.
/// - `uniform.merge_refine.output_regions` must be a Cartesian product of
///   per-axis regions (non-Cartesian multi-region selections are rejected with
///   [`PartitionedTreeTNError::InvalidOptions`]).
/// - `uniform.output_regions_by_spectator` is rejected for multi-axis
///   `AxisOrder::Sequential` (single-axis inputs fall through to the fused
///   path and accept it).
/// - `uniform.merge_refine.output_depth` must be `None` or at least each
///   intermediate axis's maximum input prefix depth so intermediate passes
///   collapse to a single term per output region.
/// - `uniform.merge_budget_sites` is checked against every transformed axis,
///   not only the current pass's, before the first pass runs, with the errors
///   and in the order of the fused path: an unknown site returns
///   [`PartitionedTreeTNError::InvalidItemSites`], a transformed site
///   [`PartitionedTreeTNError::ItemSitesNotSpectators`], and a site that no
///   patch projects (checked by the first pass)
///   [`PartitionedTreeTNError::InvalidItemSites`].
///
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for empty/short
/// axes, duplicate/unknown/nonbinary indices, a missing center, an empty state,
/// branching selections, or caller-supplied `coordinate_groups`. Operator
/// construction failures retain their operation source, and scheduler
/// validation, coverage, derived-region (`PartitionedTreeTNError::DerivedRegion`), resource, group-sum-limit, and backend failures are
/// preserved by [`QuanticsTransformError::Reconstruction`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
/// use tensor4all_quanticstransform::{
///     patched_fourier_transform_uniform, FourierOptions, UniformMergeRefineOptions,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![1.0; 4])?],
///     vec!["site"],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let result = patched_fourier_transform_uniform(
///     &state,
///     &"site",
///     &[bits],
///     FourierOptions::forward(),
///     &UniformMergeRefineOptions::default(),
/// )?;
/// assert_eq!(result.report().stopped_regions, 0);
/// assert!((result.into_partition()?.norm()? - 2.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub fn patched_fourier_transform_uniform<V>(
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
    uniform: &UniformMergeRefineOptions<V>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut lanes = TenferroLanes::new(vec![tensor4all_tensorbackend::CpuEngine::serial()])
        .map_err(|err| QuanticsTransformError::Operation {
            source: anyhow::Error::from(err),
        })?;
    patched_fourier_transform_uniform_on_lanes(
        &mut lanes, state, center, axes, options, uniform, None,
    )
}

/// Transform selected quantics axes using the fixed-output-layout uniform
/// butterfly schedule in parallel on caller-owned scheduler `lanes`.
///
/// Mirrors [`patched_fourier_transform_uniform`] (including all
/// `AxisOrder::Sequential` restrictions, such as rejecting
/// `OperatorApplication::Certified` up front with
/// [`PartitionedTreeTNError::InvalidOptions`], and rejecting
/// `OperatorApplication::Isometric` in every axis order), building the
/// Fourier operator on one of `lanes`, computing preimage norms via
/// [`ReconstructionTarget::from_partition_on_lanes`] and running Stage 0 and
/// all butterfly levels on `lanes` via
/// [`schedule_merge_refine_uniform_on_lanes`]. Results are bit-for-bit
/// invariant across lane counts when every lane runs a deterministic serial
/// engine (such as `CpuEngine::serial()`), and under
/// `OperatorApplication::Exact` the returned `report().error_bound` tracks only
/// the accumulated butterfly merge-level truncation error (`0.0` when no
/// butterfly truncation runs), excluding unmeasured Stage 0 leaf operator
/// application truncation (so it can be `0.0` at `output_depth = Some(0)` even
/// when Stage 0 truncates).
///
/// `uniform.merge_refine.max_parallel_leaf_applications` bounds the Stage 0
/// leaf applications in flight and `uniform.max_parallel_merges` the butterfly
/// jobs; neither changes the result.
///
/// `item_sites` is forwarded to [`schedule_merge_refine_uniform_on_lanes`]:
/// `None` uses the routine's own grouping, and `Some(sites)` bundles jobs by
/// spectator projected sites carried by every patch (transformed-axis sites in
/// `item_sites` return [`PartitionedTreeTNError::ItemSitesNotSpectators`] via
/// [`QuanticsTransformError::Reconstruction`]). With `AxisOrder::Sequential`
/// and two or more axes, it is forwarded to every per-axis pass, and a site of
/// any transformed axis is refused before the first pass runs.
///
/// # Errors
///
/// Returns [`QuanticsTransformError::InvalidConfiguration`] for empty/short
/// axes, duplicate/unknown/nonbinary indices, a missing center, an empty state,
/// branching selections, or caller-supplied `coordinate_groups`, and
/// [`QuanticsTransformError::Reconstruction`] with
/// [`PartitionedTreeTNError::InvalidOptions`] when more than one lane is
/// supplied and not every lane uses a serial CPU engine (`num_threads() == 1`;
/// see [`MergeRefineOptions::max_parallel_leaf_applications`]), or for
/// scheduler validation, coverage, derived-region
/// (`PartitionedTreeTNError::DerivedRegion`), resource, group-sum-limit,
/// lane-executor, or backend failures; operator construction failures retain
/// their operation source.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{PartitionedTreeTN, SubDomainTreeTN};
/// use tensor4all_quanticstransform::{
///     patched_fourier_transform_uniform_on_lanes, FourierOptions, TenferroLanes,
///     UniformMergeRefineOptions,
/// };
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_treetn::TreeTN;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(bits.clone(), vec![1.0; 4])?],
///     vec!["site"],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let result = patched_fourier_transform_uniform_on_lanes(
///     &mut lanes,
///     &state,
///     &"site",
///     &[bits],
///     FourierOptions::forward(),
///     &UniformMergeRefineOptions::default(),
///     None,
/// )?;
/// assert_eq!(result.report().stopped_regions, 0);
/// assert!((result.into_partition()?.norm()? - 2.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
pub fn patched_fourier_transform_uniform_on_lanes<V>(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
    uniform: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let normalize = options.normalize;
    patched_transform_uniform_on_lanes_with(
        lanes,
        state,
        center,
        axes,
        normalize,
        uniform,
        item_sites,
        |layout, session| {
            quantics_fourier_operator_multiaxis_on_session(layout, options.clone(), session)
        },
    )
}

/// Run the uniform butterfly schedule of
/// [`patched_fourier_transform_uniform_on_lanes`] with the per-axis-layout
/// operator that `build_operator` constructs on a caller lane.
///
/// `normalize` states that every one-axis operator has induced 2-norm 1, which
/// sets the scheduler's amplification factor to 1 (`SubsetOperatorOptions::unitary`);
/// otherwise an `n`-bit axis is taken to amplify by at most `2^(n/2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patched_transform_uniform_on_lanes_with<V, F>(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    normalize: bool,
    uniform: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
    build_operator: F,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    F: Fn(&[AxisBit], &mut Session<'_>) -> Result<QuanticsOperator, QuanticsTransformError> + Sync,
{
    let (selection, layout) = patched_path_layout(state, center, axes, &uniform.merge_refine)?;
    if uniform.axis_order == AxisOrder::Sequential
        && matches!(
            uniform.merge_refine.application,
            OperatorApplication::Certified { .. }
        )
    {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "schedule_merge_refine",
            reason: "OperatorApplication::Certified is not supported with AxisOrder::Sequential; use AxisOrder::Fused or OperatorApplication::Exact",
        }
        .into());
    }
    let axis_lengths: Vec<usize> = axes.iter().map(Vec::len).collect();
    uniform.validate_for_axes(&axis_lengths)?;
    if uniform.axis_order == AxisOrder::Sequential && axes.len() >= 2 {
        return patched_transform_uniform_sequential_on_lanes_with(
            lanes,
            state,
            center,
            axes,
            &selection,
            &layout,
            normalize,
            uniform,
            item_sites,
            &build_operator,
        );
    }
    // Build the operator on one of the caller's lanes, like every other step of
    // this entry, rather than on an engine the caller did not supply.
    let operator = hataori::map_in_lanes(lanes, vec![()], |(), engine| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = Session::new(engine);
            Ok::<_, Infallible>(build_operator(&layout, &mut session))
        })
    })
    .map_err(|err| QuanticsTransformError::Operation {
        source: anyhow::Error::from(err),
    })?
    .pop()
    .ok_or_else(|| QuanticsTransformError::Operation {
        source: anyhow::anyhow!("operator construction on the caller's lanes produced no result"),
    })??;
    let preimage = ReconstructionTarget::from_partition_on_lanes(lanes, state)?;
    let mut schedule = uniform.clone();
    schedule.axis_order = AxisOrder::Fused;
    schedule.merge_refine.coordinate_groups =
        Some(axes.iter().cloned().map(CoordinateGroup::new).collect());
    Ok(schedule_merge_refine_uniform_on_lanes(
        lanes,
        &preimage,
        center,
        &operator,
        &selection,
        &SubsetOperatorOptions { unitary: normalize },
        &schedule,
        item_sites,
    )?)
}

#[allow(clippy::too_many_arguments)]
fn patched_transform_uniform_sequential_on_lanes_with<V, F>(
    lanes: &mut TenferroLanes,
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    selection: &[DynIndex],
    layout: &[AxisBit],
    normalize: bool,
    uniform: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
    build_operator: &F,
) -> Result<MergeRefineResult<V>, QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    F: Fn(&[AxisBit], &mut Session<'_>) -> Result<QuanticsOperator, QuanticsTransformError> + Sync,
{
    // Each pass sees only its own axis as transformed, so check both site
    // lists against every axis here, in the fused path's order.
    refuse_transformed_item_sites(state, selection, item_sites)?;
    refuse_transformed_item_sites(state, selection, uniform.merge_budget_sites.as_deref())?;
    if uniform.output_regions_by_spectator.is_some() {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "schedule_merge_refine",
            reason: "output_regions_by_spectator is not supported with AxisOrder::Sequential; use AxisOrder::Fused or merge_refine.output_regions",
        }
        .into());
    }
    if let Some(depth) = uniform.merge_refine.output_depth {
        for axis in &axes[..axes.len() - 1] {
            let max_input_depth = state
                .values()
                .map(|sd| {
                    axis.iter()
                        .filter(|idx| sd.projector().get(idx).is_some())
                        .count()
                })
                .max()
                .unwrap_or(0);
            if depth < max_input_depth {
                return Err(PartitionedTreeTNError::InvalidOptions {
                    operation: "schedule_merge_refine",
                    reason: "AxisOrder::Sequential requires output_depth to be at least each intermediate axis's input prefix depth (or None)",
                }
                .into());
            }
        }
    }
    let per_axis_regions: Option<Vec<Vec<OutputRegion>>> = if let Some(regions) =
        uniform.merge_refine.output_regions.as_deref()
    {
        let mut unique_regions = BTreeSet::new();
        let mut by_axis = vec![BTreeSet::new(); axes.len()];
        for region in regions {
            unique_regions.insert(region.axes().to_vec());
            for (axis_idx, &(depth, prefix)) in region.axes().iter().enumerate() {
                by_axis[axis_idx].insert((depth, prefix));
            }
        }
        let cartesian_len = by_axis
            .iter()
            .try_fold(1usize, |acc, set| acc.checked_mul(set.len()));
        if cartesian_len != Some(unique_regions.len()) {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "schedule_merge_refine",
                reason: "AxisOrder::Sequential requires output_regions to be a Cartesian product of per-axis regions; use AxisOrder::Fused for general multi-region selections",
            }
            .into());
        }
        Some(
            by_axis
                .into_iter()
                .map(|set| {
                    set.into_iter()
                        .map(|(depth, prefix)| OutputRegion::new(depth, prefix))
                        .collect()
                })
                .collect(),
        )
    } else {
        None
    };

    let (axis_selections, axis_layouts) =
        split_axis_selections_and_layouts(selection, layout, axes.len());

    let operators = hataori::map_in_lanes(lanes, vec![()], |(), engine| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = Session::new(engine);
            let mut built = Vec::with_capacity(axis_layouts.len());
            for axis_layout in &axis_layouts {
                match build_operator(axis_layout, &mut session) {
                    Ok(op) => built.push(op),
                    Err(err) => return Ok::<_, Infallible>(Err(err)),
                }
            }
            Ok::<_, Infallible>(Ok(built))
        })
    })
    .map_err(|err| QuanticsTransformError::Operation {
        source: anyhow::Error::from(err),
    })?
    .pop()
    .ok_or_else(|| QuanticsTransformError::Operation {
        source: anyhow::anyhow!("operator construction on the caller's lanes produced no result"),
    })??;

    let subset = SubsetOperatorOptions { unitary: normalize };
    let mut current_state = state.clone();
    let mut total_error_bound = 0.0_f64;
    let last_idx = axes.len() - 1;

    let run_pass = |lanes: &mut TenferroLanes,
                    state: &PartitionedTreeTN<V>,
                    axis_idx: usize|
     -> Result<MergeRefineResult<V>, QuanticsTransformError> {
        let preimage = ReconstructionTarget::from_partition_on_lanes(lanes, state)?;
        let mut pass_schedule = uniform.clone();
        pass_schedule.axis_order = AxisOrder::Fused;
        pass_schedule.merge_refine.coordinate_groups =
            Some(vec![CoordinateGroup::new(axes[axis_idx].clone())]);
        pass_schedule.merge_refine.output_depth = uniform
            .merge_refine
            .output_depth
            .map(|d| d.min(axes[axis_idx].len()));
        pass_schedule.merge_refine.output_split_depth = uniform
            .merge_refine
            .output_split_depth
            .map(|d| d.min(axes[axis_idx].len()));
        pass_schedule.merge_refine.output_regions =
            per_axis_regions.as_ref().map(|all| all[axis_idx].clone());
        pass_schedule.output_regions_by_spectator = None;

        Ok(schedule_merge_refine_uniform_on_lanes(
            lanes,
            &preimage,
            center,
            &operators[axis_idx],
            &axis_selections[axis_idx],
            &subset,
            &pass_schedule,
            item_sites,
        )?)
    };

    for axis_idx in 0..last_idx {
        let mut pass_result = run_pass(lanes, &current_state, axis_idx)?;
        let amplification = if normalize {
            1.0
        } else {
            let remaining_bits: usize = axes[axis_idx + 1..].iter().map(Vec::len).sum();
            2.0_f64.powf(0.5 * remaining_bits as f64)
        };
        total_error_bound += pass_result.report().error_bound * amplification;

        if pass_result.regions().next().is_none() {
            pass_result.set_error_bound(total_error_bound);
            return Ok(pass_result);
        }
        current_state = pass_result.into_partition()?;
    }

    let mut final_result = run_pass(lanes, &current_state, last_idx)?;
    total_error_bound += final_result.report().error_bound;
    final_result.set_error_bound(total_error_bound);
    Ok(final_result)
}

/// Refuse `item_sites` (or `merge_budget_sites`, which the fused path checks
/// the same way) naming a site of any transformed axis, before the first
/// per-axis pass of `AxisOrder::Sequential` runs. Each pass sees only its own
/// axis as transformed, so a later axis's site would pass the first pass's
/// check. The order of the checks follows the fused path: every site is first
/// looked up in the layout (`InvalidItemSites`, `SiteIndexMismatch`), then
/// checked against `selection` (`ItemSitesNotSpectators`). Whether every patch
/// projects the sites is left to the first pass.
fn refuse_transformed_item_sites<V>(
    state: &PartitionedTreeTN<V>,
    selection: &[DynIndex],
    item_sites: Option<&[DynIndex]>,
) -> Result<(), PartitionedTreeTNError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let Some(sites) = item_sites else {
        return Ok(());
    };
    let Some(patch) = state.values().next() else {
        return Ok(());
    };
    let network = patch.data().site_index_network();
    for site in sites {
        let stored = network
            .find_node_by_index(site)
            .and_then(|node| network.site_space(node))
            .and_then(|space| space.get(site))
            .ok_or_else(|| PartitionedTreeTNError::InvalidItemSites {
                index: site.clone(),
            })?;
        if stored.dim != site.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
    }
    match sites.iter().find(|site| selection.contains(site)) {
        Some(site) => Err(PartitionedTreeTNError::ItemSitesNotSpectators {
            index: site.clone(),
        }),
        None => Ok(()),
    }
}

fn split_axis_selections_and_layouts(
    selection: &[DynIndex],
    layout: &[AxisBit],
    n_axes: usize,
) -> (Vec<Vec<DynIndex>>, Vec<Vec<AxisBit>>) {
    let mut axis_selections = vec![Vec::new(); n_axes];
    let mut axis_layouts = vec![Vec::new(); n_axes];
    for (index, bit) in selection.iter().zip(layout) {
        axis_selections[bit.axis].push(index.clone());
        axis_layouts[bit.axis].push(AxisBit {
            axis: 0,
            bit: bit.bit,
        });
    }
    (axis_selections, axis_layouts)
}

fn patched_path_layout<V>(
    state: &PartitionedTreeTN<V>,
    center: &V,
    axes: &[Vec<DynIndex>],
    options: &MergeRefineOptions<V>,
) -> Result<(Vec<DynIndex>, Vec<AxisBit>), QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if options.coordinate_groups.is_some() {
        return Err(invalid(
            "coordinate_groups is derived from Fourier axes; leave it unset",
        ));
    }
    let patch = state.values().next().ok_or_else(|| {
        invalid(
            "patched Fourier transform needs a state with site indices; provide a nonempty partition",
        )
    })?;
    let network = patch.data().site_index_network();
    if !network.has_node(center) {
        return Err(invalid(
            "Fourier center is absent from the state; choose an existing node",
        ));
    }
    path_layout(network, axes)
}

fn path_layout<V>(
    network: &SiteIndexNetwork<V, DynIndex>,
    axes: &[Vec<DynIndex>],
) -> Result<(Vec<DynIndex>, Vec<AxisBit>), QuanticsTransformError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if axes.is_empty() || axes.iter().any(|axis| axis.len() < 2) {
        return Err(invalid(
            "provide at least one Fourier axis, each with at least two bits",
        ));
    }
    let mut seen = FxHashSet::default();
    let mut by_owner: FxHashMap<V, Vec<(DynIndex, AxisBit)>> = FxHashMap::default();
    let mut terminals = HashSet::new();
    for (axis, indices) in axes.iter().enumerate() {
        for (bit, index) in indices.iter().enumerate() {
            if index.dim() != 2 {
                return Err(invalid(
                    "Fourier indices must be binary; select dimension-two indices",
                ));
            }
            if !seen.insert(index) {
                return Err(invalid(
                    "Fourier axes repeat a full index; select each index exactly once",
                ));
            }
            let owner = network.find_node_by_index(index).ok_or_else(|| {
                invalid("Fourier index is absent from the state; select full state site indices")
            })?;
            terminals.insert(
                network
                    .node_index(owner)
                    .ok_or_else(|| invalid("Fourier index owner is absent"))?,
            );
            by_owner
                .entry(owner.clone())
                .or_default()
                .push((index.clone(), AxisBit { axis, bit }));
        }
    }
    let span = network.steiner_tree_nodes(&terminals);
    let names: FxHashSet<V> = span
        .iter()
        .filter_map(|&node| network.node_name(node).cloned())
        .collect();
    let mut ends = Vec::new();
    for node in &names {
        let degree = network
            .neighbors(node)
            .filter(|next| names.contains(next))
            .count();
        if degree > 2 {
            return Err(invalid(
                "Fourier selected indices must lie on one tree path; split branching selections",
            ));
        }
        if degree <= 1 {
            ends.push(node.clone());
        }
    }
    ends.sort();
    let mut current = ends.into_iter().next();
    let mut previous = None;
    let mut selection = Vec::with_capacity(seen.len());
    let mut layout = Vec::with_capacity(seen.len());
    while let Some(node) = current {
        if let Some(entries) = by_owner.remove(&node) {
            for (index, bit) in entries {
                selection.push(index);
                layout.push(bit);
            }
        }
        current = network
            .neighbors(&node)
            .find(|next| names.contains(next) && Some(next) != previous.as_ref());
        previous = Some(node);
    }
    if !by_owner.is_empty() {
        return Err(invalid(
            "Fourier selected indices must share one connected tree path",
        ));
    }
    Ok((selection, layout))
}
