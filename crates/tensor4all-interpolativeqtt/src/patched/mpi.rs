//! Collective adapter for the shared TreeTN patch kernel and wave transitions.
//!
//! Protocol conventions follow tensor4all-partitionedtreetn's
//! `adaptive_interpolation/mpi.rs`; numerical work stays in `super::patch_body`.
//! Host transport uses only public TreeTN chain readout/rebuild APIs.

use std::convert::Infallible;
use std::error::Error;
use std::num::NonZeroUsize;

use hataori::{broadcast, gather, pmap_lanes, LocalMode, PmapOptions};
use hataori_tenferro::TenferroLanes;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use tensor4all_core::{ColMajorArray, ColMajorArrayRef};
use tensor4all_tensorbackend::Exec;
use tensor4all_treetn::TreeTN;

#[cfg(all(feature = "hataori-mpi", not(feature = "hataori-mpi-rsmpi-rt")))]
use mpi as mpi_api;
use mpi_api::traits::Communicator;
#[cfg(feature = "hataori-mpi-rsmpi-rt")]
use mpi_rt as mpi_api;

use super::{
    patch_body, BoxSpec, InterpolativePatch, PatchOutcome, PatchedInterpolativeOptions, Plan,
    WaveState,
};
use crate::error::{invalid_argument, InterpolativeQttError, Result};
use crate::InterpolativeScalar;

fn fan_out(message: impl Into<String>) -> InterpolativeQttError {
    InterpolativeQttError::FanOut {
        message: message.into(),
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct WireBox {
    prefix: Vec<Vec<usize>>,
    depth: usize,
}

impl WireBox {
    fn encode(patch: &BoxSpec) -> Self {
        Self {
            prefix: patch.prefix.clone(),
            depth: patch.depth,
        }
    }

    fn decode<T: InterpolativeScalar>(self, plan: &Plan<'_, T>) -> Result<BoxSpec> {
        if self.depth > plan.max_depth
            || self.depth >= plan.num_bits
            || self.prefix.len() != plan.domain.ndims()
            || self
                .prefix
                .iter()
                .any(|axis| axis.len() != self.depth || axis.iter().any(|&b| b > 1))
        {
            return Err(invalid_argument("invalid wire prefix or depth"));
        }
        let mut domain = plan.domain.clone();
        for level in 0..self.depth {
            let mask = self
                .prefix
                .iter()
                .enumerate()
                .fold(0, |mask, (axis, bits)| mask | (bits[level] << axis));
            domain = domain
                .split()?
                .into_iter()
                .nth(mask)
                .ok_or_else(|| invalid_argument("invalid wire child mask"))?;
        }
        Ok(BoxSpec {
            domain,
            prefix: self.prefix,
            depth: self.depth,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct WireCore<T> {
    shape: Vec<usize>,
    values: Vec<T>,
}

#[derive(Debug, Serialize, Deserialize)]
struct WirePatch<T> {
    cores: Vec<WireCore<T>>,
    error_estimate: f64,
}

impl<T: InterpolativeScalar> WirePatch<T> {
    fn encode(patch: InterpolativePatch) -> Result<Self> {
        let cores = patch
            .tree
            .chain_cores::<T>(&patch.site_indices)?
            .into_iter()
            .map(|core| WireCore {
                shape: core.shape().to_vec(),
                values: core.into_data(),
            })
            .collect();
        Ok(Self {
            cores,
            error_estimate: patch.error_estimate,
        })
    }

    fn decode(self, spec: BoxSpec, num_bits: usize, site_dim: usize) -> Result<PatchOutcome> {
        if !self.error_estimate.is_finite() || self.error_estimate < 0.0 {
            return Err(invalid_argument("invalid wire error estimate"));
        }
        if spec.depth >= num_bits || self.cores.len() != num_bits - spec.depth {
            return Err(invalid_argument(
                "wire core count does not match remaining bit depth",
            ));
        }
        let cores = self
            .cores
            .into_iter()
            .map(|core| {
                if core.shape.len() != 3 || core.shape[1] != site_dim {
                    return Err(invalid_argument(
                        "wire core must have shape [left bond, fused site, right bond]",
                    ));
                }
                // ColMajorArray checks element counts and overflow; TreeTN checks
                // positive dimensions, unit boundaries and adjacent bond agreement.
                Ok(ColMajorArray::new(core.values, core.shape)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let (tree, site_indices) = TreeTN::from_chain_cores(cores)?;
        Ok(PatchOutcome {
            patch: Some(InterpolativePatch {
                prefix: spec.prefix.clone(),
                tree,
                site_indices,
                external_index: None,
                error_estimate: self.error_estimate,
            }),
            spec,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum FailureCategory {
    InvalidArgument,
    Evaluation,
    BatchLength { expected: usize, actual: usize },
    NonFinite,
    NotConverged,
    ChebyshevNotConverged,
    PatchLimit { limit: usize },
    Execution,
    MatrixMultiply,
    LaneExecution,
    FanOut,
    CoreArray,
    Tree,
}

impl FailureCategory {
    fn of(error: &InterpolativeQttError) -> Self {
        match error {
            InterpolativeQttError::InvalidArgument { .. } => Self::InvalidArgument,
            InterpolativeQttError::Evaluation { .. } => Self::Evaluation,
            InterpolativeQttError::BatchLength { expected, actual } => Self::BatchLength {
                expected: *expected,
                actual: *actual,
            },
            InterpolativeQttError::NonFinite => Self::NonFinite,
            InterpolativeQttError::NotConverged { .. } => Self::NotConverged,
            InterpolativeQttError::ChebyshevNotConverged { .. } => Self::ChebyshevNotConverged,
            InterpolativeQttError::PatchLimit { limit } => Self::PatchLimit { limit: *limit },
            InterpolativeQttError::Execution { .. } => Self::Execution,
            InterpolativeQttError::MatrixMultiply(_) => Self::MatrixMultiply,
            InterpolativeQttError::LaneExecution(_) => Self::LaneExecution,
            InterpolativeQttError::FanOut { .. } => Self::FanOut,
            InterpolativeQttError::CoreArray(_) => Self::CoreArray,
            InterpolativeQttError::Tree(_) => Self::Tree,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct WireFailure {
    rank: i32,
    prefix: Vec<Vec<usize>>,
    category: FailureCategory,
    message: String,
}

impl WireFailure {
    fn new(rank: i32, prefix: Vec<Vec<usize>>, error: InterpolativeQttError) -> Self {
        Self {
            rank,
            prefix,
            category: FailureCategory::of(&error),
            message: error.to_string(),
        }
    }

    fn into_error(self, position: usize) -> InterpolativeQttError {
        fan_out(format!(
            "rank {}, wave item {}, prefix {:?}, category {:?}: {}",
            self.rank, position, self.prefix, self.category, self.message
        ))
    }
}

/// `None` is a box that must split, see [`PatchOutcome::patch`].
type WireOutcome<T> = std::result::Result<Option<WirePatch<T>>, WireFailure>;

/// Bitwise comparison avoids accepting different near-threshold configurations.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Configuration {
    root: i32,
    lanes: usize,
    scalar: String,
    lower: Vec<u64>,
    upper: Vec<u64>,
    bits: usize,
    degree: usize,
    tolerance: u64,
    compression: u64,
    bond: Option<usize>,
    depth: Option<usize>,
    patches: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct Validation {
    configuration: Configuration,
    error: Option<String>,
}

/// Root zero bootstraps agreement so even differing/invalid requested roots
/// cannot strand a participant in a root-dependent collective.
fn agree_validation<C: Communicator>(world: &C, local: Validation) -> Result<()> {
    let validations =
        gather(world, 0, local).map_err(|e| fan_out(format!("validation gather: {e}")))?;
    let error = validations.map(|values| {
        for (rank, value) in values.iter().enumerate() {
            if let Some(error) = &value.error {
                return Some(format!("validation on rank {rank}: {error}"));
            }
            if value.configuration.root < 0 || value.configuration.root >= world.size() {
                return Some(format!("validation on rank {rank}: MPI root is outside the communicator"));
            }
            if value.configuration.lanes == 0 {
                return Some(format!("validation on rank {rank}: lane count must be positive"));
            }
            if values.first().is_some_and(|first| first.configuration != value.configuration) {
                return Some(format!("validation on rank {rank}: configuration differs from rank 0 (root, lane count, scalar or numerical options)"));
            }
        }
        None
    });
    match broadcast(world, 0, error).map_err(|e| fan_out(format!("validation broadcast: {e}")))? {
        Some(error) => Err(fan_out(error)),
        None => Ok(()),
    }
}

/// Converge root-only decode/assembly/transition work before any rank returns.
/// Only root driver limits keep their typed error; all other failures share
/// the exact same message-only boundary on every rank.
fn agree_root_result<C: Communicator, R>(world: &C, root: i32, local: Result<R>) -> Result<R> {
    let error = (world.rank() == root).then(|| {
        local.as_ref().err().map(|e| match e {
            InterpolativeQttError::FanOut { message } => message.clone(),
            _ => e.to_string(),
        })
    });
    let agreed = broadcast(world, root, error)
        .map_err(|e| fan_out(format!("root outcome broadcast: {e}")))?;
    match agreed {
        None => local,
        Some(message) => match local {
            Err(
                error @ (InterpolativeQttError::NotConverged { .. }
                | InterpolativeQttError::PatchLimit { .. }),
            ) if world.rank() == root => Err(error),
            _ => Err(fan_out(message)),
        },
    }
}

// INVARIANT: the approved collective API prepends world/lanes/root to the existing numerical arguments.
#[allow(clippy::too_many_arguments)]
/// Distribute dyadic interpolation patches over MPI ranks and caller-owned lanes.
///
/// All ranks call collectively on the MPI initialization thread, with FUNNELED
/// or stronger MPI support, identical numerical arguments, the same valid
/// `root` rank, and the same positive number of engines in `lanes`. `lower`,
/// `upper`, `num_bits`, `polynomial_degree`, and `options` have the constraints
/// of [`super::interpolate_patched_nd`]. Only root receives `Some(patches)`, in
/// canonical prefix order; peers receive `None`.
///
/// `evaluate` exists on every rank and receives physical column-major points
/// of shape `[dimension, batch]` and the executing engine's token. It must be
/// pure, independent of rank/scheduling, and perform no MPI calls. Each rank
/// has `P` lanes of `B` engine threads: budget `P * B` numerical threads plus
/// coordinator overhead within its CPU allocation. Sampling, validation and
/// compression use those engines without a global backend. Scheduling fixes
/// `Outer`, batch size `P`, and no prefetch. Small waves leave lanes idle;
/// budgets are not rebalanced.
///
/// MPI transports compressed column-major host cores, preserving values and
/// gauge, but reconstructs fresh site indices and drops canonical-region
/// metadata. Error estimates keep the serial sampled per-value meaning, not a
/// rigorous certificate. Identical adaptive prefixes are expected only for
/// homogeneous native/faer runs; heterogeneous CPUs can change threshold decisions.
///
/// # Errors
/// [`InterpolativeQttError::FanOut`] converges validation, patch, scheduler and
/// root-only decode failures. All patch failures, including root-local ones,
/// lose their original Rust source/downcast identity and carry rank, patch,
/// category and diagnostic text. The first failing patch in canonical order
/// wins. Root driver limits keep [`InterpolativeQttError::NotConverged`] or
/// [`InterpolativeQttError::PatchLimit`]; peers get `FanOut` with that diagnostic.
/// Process death, panics, OOM and arbitrary transport failure are not recovered.
///
/// # Examples
/// Run the asserted example `examples/patched_mpi.rs` under `mpiexec -n 2`;
/// it initializes MPI with FUNNELED support and constructs the lanes. A single
/// process can exercise the same collective:
/// ```
/// # use std::convert::Infallible;
/// # use hataori_tenferro::TenferroLanes;
/// # use tensor4all_tensorbackend::CpuBackend;
/// # use tensor4all_interpolativeqtt::{interpolate_patched_nd_mpi, PatchedInterpolativeOptions};
/// # #[cfg(feature = "hataori-mpi-rsmpi-rt")]
/// # use mpi_rt as mpi;
/// let (universe, support) = mpi::initialize_with_threading(mpi::Threading::Funneled).unwrap();
/// assert!(support >= mpi::Threading::Funneled);
/// let mut lanes = TenferroLanes::new(vec![CpuBackend::with_threads(1)?.into_engine()])?;
/// let patches = interpolate_patched_nd_mpi(&universe.world(), &mut lanes, 0,
///     |p, _| Ok::<_, Infallible>(p.data().iter().map(|x| 1.0 + x).collect()),
///     &[0.0], &[1.0], 3, 2, &PatchedInterpolativeOptions::default())?.unwrap();
/// assert_eq!(patches.len(), 1);
/// assert!((patches[0].tree.evaluate_point(&patches[0].site_indices, &[1, 0, 1])?.real() - 1.625).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn interpolate_patched_nd_mpi<T, F, E, C>(
    world: &C,
    lanes: &mut TenferroLanes,
    root: i32,
    evaluate: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<Option<Vec<InterpolativePatch>>>
where
    T: InterpolativeScalar + Send + Sync + Serialize + DeserializeOwned,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E> + Sync,
    E: Into<Box<dyn Error + Send + Sync>>,
    C: Communicator,
{
    let plan = Plan::<T>::new(lower, upper, num_bits, polynomial_degree, options);
    let error = if mpi_api::environment::threading_support() < mpi_api::Threading::Funneled {
        Some("MPI must provide FUNNELED or stronger thread support".to_owned())
    } else {
        plan.as_ref().err().map(ToString::to_string)
    };
    agree_validation(
        world,
        Validation {
            configuration: Configuration {
                root,
                lanes: lanes.lane_count(),
                scalar: std::any::type_name::<T>().to_owned(),
                lower: lower.iter().map(|x| x.to_bits()).collect(),
                upper: upper.iter().map(|x| x.to_bits()).collect(),
                bits: num_bits,
                degree: polynomial_degree,
                tolerance: options.tolerance.to_bits(),
                compression: options.compression_tolerance.to_bits(),
                bond: options.max_bond_dim,
                depth: options.max_depth,
                patches: options.max_patches,
            },
            error,
        },
    )?;
    let plan = plan.map_err(|e| fan_out(format!("validated plan unavailable: {e}")))?;
    let rank = world.rank();
    let mut state = (rank == root).then(|| WaveState::new(&plan));
    let scheduling = PmapOptions {
        root,
        batch_size: NonZeroUsize::new(lanes.lane_count())
            .ok_or_else(|| fan_out("validated lane count is zero"))?,
        local_mode: LocalMode::Outer,
        prefetch: false,
    };
    loop {
        let complete = state.as_ref().map(|state| state.wave.is_empty());
        if broadcast(world, root, complete).map_err(|e| fan_out(format!("wave control: {e}")))? {
            break;
        }
        let wave = state.as_mut().map(|state| std::mem::take(&mut state.wave));
        let items = wave
            .as_ref()
            .map(|wave| wave.iter().map(WireBox::encode).collect());
        let outcomes = pmap_lanes(world, lanes, scheduling, items, |wire: WireBox, engine| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let prefix = wire.prefix.clone();
                let outcome = wire
                    .decode(&plan)
                    .and_then(|spec| patch_body(&plan, &evaluate, spec, engine))
                    .and_then(|outcome| outcome.patch.map(WirePatch::encode).transpose())
                    .map_err(|error| WireFailure::new(rank, prefix, error));
                // Keep numerical failures as data, preserving canonical failure selection.
                Ok::<WireOutcome<T>, Infallible>(outcome)
            })
        })
        .map_err(|e| fan_out(format!("MPI scheduler: {e}")))?;
        let result = match (state.as_mut(), wave, outcomes) {
            (Some(state), Some(wave), Some(outcomes)) => decode_wave(outcomes, wave, &plan)
                .and_then(|outcomes| state.advance(&plan, outcomes)),
            (None, None, None) => Ok(()),
            _ => Err(fan_out(
                "MPI scheduler returned outcomes to an unexpected rank",
            )),
        };
        agree_root_result(world, root, result)?;
    }
    let result = Ok(state.map(WaveState::finish));
    agree_root_result(world, root, result)
}

fn decode_wave<T: InterpolativeScalar>(
    outcomes: Vec<WireOutcome<T>>,
    wave: Vec<BoxSpec>,
    plan: &Plan<'_, T>,
) -> Result<Vec<PatchOutcome>> {
    if outcomes.len() != wave.len() {
        return Err(fan_out("root decode: wave outcome count mismatch"));
    }
    outcomes
        .into_iter()
        .zip(wave)
        .enumerate()
        .map(|(position, (outcome, spec))| {
            match outcome.map_err(|error| error.into_error(position))? {
                Some(patch) => patch
                    .decode(spec, plan.num_bits, plan.site_dim)
                    .map_err(|e| fan_out(format!("root decode: {e}"))),
                None if spec.depth < plan.max_depth => Ok(PatchOutcome { spec, patch: None }),
                None => Err(fan_out("root decode: split of a box at the depth limit")),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
