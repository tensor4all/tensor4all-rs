//! Budgeted dense edge-local matrices and LUCI factors.

use std::mem::size_of;

use tensor4all_core::IdxTensor;
use tensor4all_core::RrLUOptions;
use tensor4all_tensorbackend::Matrix;
use tensor4all_treetn::TreeTN;

use crate::{
    frames::InputFrameStore,
    problem::{enforce_limit, DirectedEdgeId, PreparedTreeProblem},
    rank_hysteresis::{kept_rank, RANK_HYSTERESIS_FACTOR},
    samples::{CandidateSets, ComponentSample, SampleId},
    Result, TreeAciError, TreeAciNode, TreeAciOptions, TreeAciScalar, TreeElementwiseBatch,
};

#[derive(Clone, Debug)]
pub(crate) struct LocalUpdateResult<T> {
    pub(crate) row_samples: Vec<ComponentSample>,
    pub(crate) col_samples: Vec<ComponentSample>,
    pub(crate) left: Matrix<T>,
    pub(crate) right: Matrix<T>,
    pub(crate) pivot_errors: Vec<f64>,
    pub(crate) sampled_scale: f64,
    pub(crate) row_count: usize,
    pub(crate) col_count: usize,
    #[cfg(test)]
    pub(crate) local_values: Vec<T>,
}

/// An edge's current pivots, offered as extra rows and columns of its local
/// matrix after the candidate grid (#1273).
///
/// Each entry is an interned sample of the side's directed edge, so its frame
/// is already stored and costs no contraction. The entries take part in the
/// pivot search only: the factors are cut back to the grid before the cores
/// are written. An entry must not also be a grid sample.
#[derive(Clone, Debug, Default)]
pub(crate) struct RetainedPivots {
    /// Samples of the forward directed edge: extra rows.
    pub(crate) rows: Vec<(SampleId, ComponentSample)>,
    /// Samples of the reverse directed edge: extra columns.
    pub(crate) cols: Vec<(SampleId, ComponentSample)>,
}

impl RetainedPivots {
    /// Logical bytes of the extra candidate records, charged like the grid's.
    fn metadata_bytes(&self) -> Option<usize> {
        self.rows
            .iter()
            .chain(&self.cols)
            .try_fold(0usize, |bytes, (_, sample)| {
                sample
                    .incoming
                    .len()
                    .checked_mul(size_of::<(DirectedEdgeId, SampleId)>())
                    .and_then(|pairs| pairs.checked_add(size_of::<ComponentSample>()))
                    .and_then(|record| bytes.checked_add(record))
            })
    }
}

/// Converts a local matrix between sampled-output units and the units used by
/// the selected tolerance mode.
///
/// Relative truncation factors a unit-scaled matrix, so the RRLU pivot floor is
/// independent of the operator's overall magnitude. Absolute truncation keeps
/// the raw matrix so both its configured threshold and pivot floor stay in raw
/// units. The magnitude-bearing factor and pivot errors are restored after a
/// relative-mode factorization.
#[derive(Clone, Copy, Debug)]
struct LocalMatrixScale {
    normalizer: f64,
}

impl LocalMatrixScale {
    fn new(normalizer: f64) -> Self {
        Self { normalizer }
    }

    fn normalize<T: TreeAciScalar>(self, matrix: &mut Matrix<T>) {
        if self.normalizer == 1.0 {
            return;
        }
        for value in matrix.as_col_major_mut_slice() {
            *value = value.div_real(self.normalizer);
        }
    }

    fn restore<T: TreeAciScalar>(self, magnitude_factor: &mut Matrix<T>, pivot_errors: &mut [f64]) {
        if self.normalizer == 1.0 {
            return;
        }
        let multiplier = <T as tensor4all_core::Scalar>::from_f64(self.normalizer);
        for value in magnitude_factor.as_col_major_mut_slice() {
            *value = *value * multiplier;
        }
        for error in pivot_errors {
            *error *= self.normalizer;
        }
    }
}

/// Shape and budget charges of one directed edge's local matrix, planned
/// before any of its values is evaluated.
///
/// Rows are the source node's local coordinate times the candidate sets of
/// its other incoming bonds; columns are the same for the target node. These
/// grids come first; the retained pivots of [`RetainedPivots`], if any, follow
/// them. The plan depends only on the candidate sets and the retained pivots,
/// so two trees evaluated on the same candidates (the inputs and the output)
/// share one shape.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalMatrixPlan {
    forward: DirectedEdgeId,
    reverse: DirectedEdgeId,
    /// Rows and columns of the candidate grid, before the retained pivots.
    grid_row_count: usize,
    grid_col_count: usize,
    /// All rows and columns, retained pivots included.
    pub(crate) row_count: usize,
    pub(crate) col_count: usize,
    pub(crate) point_count: usize,
    input_value_elements: usize,
    metadata_bytes: usize,
    reserved_bytes: usize,
}

/// Plans the local matrix of `forward` for `inputs` and charges every budget
/// its evaluation needs, before anything is allocated.
///
/// # Arguments
///
/// * `frames` - the frame store of `inputs` (not necessarily of the problem's
///   inputs: the residual refresh plans the output's values with the output's
///   own store).
/// * `held_bytes` - bytes the caller keeps live while these values are
///   evaluated, charged on top of the evaluation's own buffers. `0` for a
///   commit.
/// * `retained` - pivots appended after the grid; empty for none.
///
/// # Errors
///
/// Returns [`TreeAciError::NoInputs`] for no tree,
/// [`TreeAciError::ResourceLimit`] when a candidate, element or working-byte
/// limit is exceeded, and [`TreeAciError::SizeOverflow`] or
/// [`TreeAciError::InternalInvariant`] on inconsistent metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_local_matrix<T, V>(
    inputs: &[TreeTN<IdxTensor, V>],
    problem: &PreparedTreeProblem<V>,
    candidates: &CandidateSets,
    frames: &InputFrameStore<T>,
    forward: DirectedEdgeId,
    options: &TreeAciOptions<V>,
    held_bytes: usize,
    retained: &RetainedPivots,
) -> Result<LocalMatrixPlan>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    if inputs.is_empty() {
        return Err(TreeAciError::NoInputs);
    }
    let edge = problem
        .directed_edges
        .get(forward)
        .ok_or(TreeAciError::InternalInvariant {
            message: "local update references an unknown directed edge",
        })?;
    let reverse = edge.reverse;
    // Plan both Cartesian sides and charge their records/pairs before either
    // Vec is allocated. Element limits alone do not bound candidate metadata.
    let row_layout = candidate_layout(
        problem,
        candidates,
        forward,
        "candidate rows",
        options.max_candidate_rows,
    )?;
    let col_layout = candidate_layout(
        problem,
        candidates,
        reverse,
        "candidate columns",
        options.max_candidate_cols,
    )?;
    let metadata_bytes = row_layout
        .bytes
        .checked_add(col_layout.bytes)
        .and_then(|bytes| bytes.checked_add(retained.metadata_bytes()?))
        .ok_or(TreeAciError::SizeOverflow {
            context: "local candidate metadata bytes",
        })?;
    enforce_limit("working bytes", metadata_bytes, options.max_working_bytes)?;
    let grid_row_count = row_layout.count;
    let grid_col_count = col_layout.count;
    let row_count =
        grid_row_count
            .checked_add(retained.rows.len())
            .ok_or(TreeAciError::SizeOverflow {
                context: "candidate rows",
            })?;
    let col_count =
        grid_col_count
            .checked_add(retained.cols.len())
            .ok_or(TreeAciError::SizeOverflow {
                context: "candidate columns",
            })?;
    enforce_limit("candidate rows", row_count, options.max_candidate_rows)?;
    enforce_limit("candidate columns", col_count, options.max_candidate_cols)?;
    let point_count = row_count
        .checked_mul(col_count)
        .ok_or(TreeAciError::SizeOverflow {
            context: "local matrix elements",
        })?;
    enforce_limit(
        "local matrix elements",
        point_count,
        problem.max_local_matrix_elements,
    )?;
    let input_value_elements =
        inputs
            .len()
            .checked_mul(point_count)
            .ok_or(TreeAciError::SizeOverflow {
                context: "local input value elements",
            })?;
    let max_cut_rank = (0..inputs.len()).try_fold(0usize, |max_rank, input| {
        Ok::<usize, TreeAciError>(max_rank.max(frames.bond_dim(input, forward)?))
    })?;
    // Everything charged here stays live while candidate frames are built, so
    // it is what the candidate-frame kernels may *not* spend.
    let reserved_bytes = reserved_working_bytes::<T>(
        input_value_elements,
        point_count,
        row_count,
        col_count,
        max_cut_rank,
    )?
    .checked_add(metadata_bytes)
    .and_then(|bytes| bytes.checked_add(held_bytes))
    .ok_or(TreeAciError::SizeOverflow {
        context: "local frame reservation bytes",
    })?;
    let candidate_frame_scratch =
        inputs
            .iter()
            .enumerate()
            .try_fold(0usize, |peak, (input, _)| {
                let row_scratch = frames.enumerated_candidate_frame_scratch_elements(
                    problem,
                    input,
                    forward,
                    candidates,
                    reserved_bytes,
                )?;
                let col_scratch = frames.enumerated_candidate_frame_scratch_elements(
                    problem,
                    input,
                    reverse,
                    candidates,
                    reserved_bytes,
                )?;
                Ok::<usize, TreeAciError>(peak.max(row_scratch).max(col_scratch))
            })?;
    let working_bytes = candidate_frame_scratch
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_add(reserved_bytes))
        .ok_or(TreeAciError::SizeOverflow {
            context: "local matrix working bytes",
        })?;
    enforce_limit("working bytes", working_bytes, options.max_working_bytes)?;
    Ok(LocalMatrixPlan {
        forward,
        reverse,
        grid_row_count,
        grid_col_count,
        row_count,
        col_count,
        point_count,
        input_value_elements,
        metadata_bytes,
        reserved_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn materialize_and_factor_edge<T, V, F>(
    inputs: &[TreeTN<IdxTensor, V>],
    problem: &PreparedTreeProblem<V>,
    candidates: &CandidateSets,
    frames: &InputFrameStore<T>,
    forward: DirectedEdgeId,
    options: &TreeAciOptions<V>,
    left_orthogonal: bool,
    previous_rank: Option<usize>,
    retained: &RetainedPivots,
    operator: &mut F,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<LocalUpdateResult<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
    F: for<'batch> FnMut(TreeElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    #[cfg(test)]
    let preparation_started = std::time::Instant::now();
    let plan = plan_local_matrix(
        inputs, problem, candidates, frames, forward, options, 0, retained,
    )?;
    let LocalMatrixPlan {
        grid_row_count,
        grid_col_count,
        row_count,
        col_count,
        input_value_elements,
        metadata_bytes,
        ..
    } = plan;
    let factor_rank_bound = options
        .max_bond_dim
        .unwrap_or(usize::MAX)
        .min(row_count)
        .min(col_count)
        .max(1);
    let left_elements =
        row_count
            .checked_mul(factor_rank_bound)
            .ok_or(TreeAciError::SizeOverflow {
                context: "left local factor elements",
            })?;
    let right_elements =
        col_count
            .checked_mul(factor_rank_bound)
            .ok_or(TreeAciError::SizeOverflow {
                context: "right local factor elements",
            })?;
    enforce_limit("core elements", left_elements, problem.max_core_elements)?;
    enforce_limit("core elements", right_elements, problem.max_core_elements)?;
    let luci_bytes = tensor4all_core::matrix_luci_factors_working_bytes::<T>(
        row_count,
        col_count,
        factor_rank_bound,
    )
    .ok_or(TreeAciError::SizeOverflow {
        context: "local LUCI working bytes",
    })?;
    let factor_bytes = input_value_elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| bytes.checked_add(luci_bytes))
        // Selected pivot samples coexist with both full candidate lists.
        .and_then(|bytes| {
            metadata_bytes
                .checked_mul(2)
                .and_then(|meta| bytes.checked_add(meta))
        })
        .ok_or(TreeAciError::SizeOverflow {
            context: "local factor working bytes",
        })?;
    enforce_limit("working bytes", factor_bytes, options.max_working_bytes)?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.local_preparation += preparation_started.elapsed();
    });
    let (row_candidates, col_candidates, local_values) = evaluate_local_matrix(
        inputs, problem, candidates, frames, &plan, retained, operator, exec,
    )?;
    let sampled_scale = local_values.iter().copied().fold(0.0_f64, |scale, value| {
        scale.max(tensor4all_core::Scalar::abs_val(value))
    });
    #[cfg(test)]
    let retained_local_values = local_values.clone();
    // Use the same numeric tolerance in RRLU as the selected matrix units:
    // relative mode normalizes the matrix, while absolute mode leaves it raw.
    let tolerance = options.tolerance_policy();
    let local_scale = LocalMatrixScale::new(tolerance.local_normalizer(sampled_scale));
    let mut matrix = Matrix::from_col_major_vec(row_count, col_count, local_values);
    local_scale.normalize(&mut matrix);
    #[cfg(test)]
    let luci_started = std::time::Instant::now();
    let threshold = tolerance.local_threshold();
    let max_bond_dim = options.max_bond_dim.unwrap_or(usize::MAX);
    let mut factors = match previous_rank {
        None => exec.luci_factors(
            matrix,
            RrLUOptions {
                max_bond_dim,
                rel_tol: 0.0,
                abs_tol: threshold,
                left_orthogonal,
            },
        )?,
        // Search down to the lowered threshold once, then keep the prefix the
        // hysteresis rule allows (#784).
        Some(previous_rank) => exec.luci_factors_with_rank_selection(
            matrix,
            RrLUOptions {
                max_bond_dim,
                rel_tol: 0.0,
                abs_tol: threshold / RANK_HYSTERESIS_FACTOR,
                left_orthogonal,
            },
            |pivot_errors| kept_rank(pivot_errors, threshold, previous_rank),
        )?,
    };
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.luci += luci_started.elapsed();
    });
    // Only the factor holding raw pivot rows/columns carries the magnitude;
    // the interpolative factor `A[:, J] A[I, J]^-1` (or its transpose) is
    // invariant under relative-mode normalization.
    let magnitude_factor = if left_orthogonal {
        &mut factors.right
    } else {
        &mut factors.left
    };
    local_scale.restore(magnitude_factor, &mut factors.pivot_errors);
    let (left, right, row_indices, col_indices) = if factors.rank == 0 {
        let (left, right) = zero_rank_one_skeleton(row_count, col_count, left_orthogonal)?;
        (left, right, vec![0], vec![0])
    } else {
        (
            factors.left,
            factors.right,
            factors.row_indices,
            factors.col_indices,
        )
    };
    let row_samples = select_pivot_samples(row_indices, &row_candidates)?;
    let col_samples = select_pivot_samples(col_indices, &col_candidates)?;
    // Retained pivots take part in the search only: the cores keep the grid.
    let (left, right) = restrict_to_grid(left, right, grid_row_count, grid_col_count)?;
    Ok(LocalUpdateResult {
        row_samples,
        col_samples,
        left,
        right,
        pivot_errors: factors.pivot_errors,
        sampled_scale,
        row_count,
        col_count,
        #[cfg(test)]
        local_values: retained_local_values,
    })
}

/// Evaluates every input on every point of a planned local matrix, as
/// `values[input + inputs.len() * (row + row_count * col)]`.
///
/// # Errors
///
/// Propagates frame-kernel failures and returns
/// [`TreeAciError::InternalInvariant`] when the packed frames disagree with
/// the plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn local_input_values<T, V>(
    inputs: &[TreeTN<IdxTensor, V>],
    problem: &PreparedTreeProblem<V>,
    frames: &InputFrameStore<T>,
    plan: &LocalMatrixPlan,
    row_candidates: &[ComponentSample],
    col_candidates: &[ComponentSample],
    retained: &RetainedPivots,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<Vec<T>>
where
    T: TreeAciScalar,
    V: TreeAciNode,
{
    let LocalMatrixPlan {
        forward,
        reverse,
        grid_row_count,
        grid_col_count,
        row_count,
        col_count,
        point_count,
        input_value_elements,
        reserved_bytes,
        ..
    } = *plan;
    if row_candidates.len() != grid_row_count
        || col_candidates.len() != grid_col_count
        || retained.rows.len() != row_count - grid_row_count
        || retained.cols.len() != col_count - grid_col_count
    {
        return Err(TreeAciError::InternalInvariant {
            message: "local matrix candidates disagree with their plan",
        });
    }
    let mut input_values = vec![T::default(); input_value_elements];
    #[cfg(test)]
    let input_frames_started = std::time::Instant::now();
    // Per input, `input_values[.., point] = row_frames[row] . col_frames[col]`
    // is one (row_count x chi) times (chi x col_count) matrix product, not a
    // per-point scalar dot product: pack each side's candidate frame vectors
    // into packed dense matrices and let BLAS do the O(row*col*chi)
    // contraction in one `mat_mul_owned` call. The candidate-frame cache and
    // frame batching no longer create a Vec<Vec<T>> round trip; only the
    // row-side flat layout conversion and O(row*col) scatter remain plain
    // loops.
    if point_count > 0 {
        for input in 0..inputs.len() {
            #[cfg(test)]
            let row_frames_started = std::time::Instant::now();
            let row_input_frames = frames.candidate_frames_for_edge_rows(
                inputs,
                problem,
                input,
                forward,
                row_candidates,
                reserved_bytes,
                exec,
            )?;
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.local_row_frames += row_frames_started.elapsed();
            });
            #[cfg(test)]
            let col_frames_started = std::time::Instant::now();
            let col_input_frames = frames.candidate_frames_for_edge(
                inputs,
                problem,
                input,
                reverse,
                col_candidates,
                reserved_bytes,
                exec,
            )?;
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.local_col_frames += col_frames_started.elapsed();
            });
            #[cfg(test)]
            let pack_started = std::time::Instant::now();
            let bond_dim = row_input_frames.bond_dim();
            if col_input_frames.bond_dim() != bond_dim
                || row_input_frames.candidate_count() != grid_row_count
                || col_input_frames.candidate_count() != grid_col_count
            {
                return Err(TreeAciError::InternalInvariant {
                    message: "packed input frames have inconsistent candidate dimensions",
                });
            }
            if bond_dim == 0 {
                continue;
            }
            #[cfg(test)]
            let use_legacy_frame_pack =
                std::env::var("T4A_TREEACI_USE_LEGACY_LOCAL_FRAME_PACK").as_deref() == Ok("1");
            #[cfg(test)]
            let (row_candidate_matrix, col_bond_matrix) = if use_legacy_frame_pack {
                // [AI Supplied] Diagnostic-only pre-#714 path. It exists only
                // for the paired release measurement and reproduces the old
                // per-candidate extraction plus two flat repacks.
                crate::state::profile_debug_stats::record(|stats| {
                    stats.local_legacy_frame_vectors += row_count + col_count;
                    stats.local_legacy_frame_values += (row_count + col_count) * bond_dim;
                });
                let row_frames = row_input_frames.to_candidate_vecs();
                let col_frames = col_input_frames.to_candidate_vecs();
                let mut row_flat = Vec::with_capacity(grid_row_count * bond_dim);
                for bond in 0..bond_dim {
                    for frame in &row_frames {
                        row_flat.push(frame[bond]);
                    }
                }
                let col_flat = col_frames
                    .iter()
                    .flat_map(|frame| frame.iter().copied())
                    .collect::<Vec<_>>();
                (
                    Matrix::from_col_major_vec(grid_row_count, bond_dim, row_flat),
                    Matrix::from_col_major_vec(bond_dim, grid_col_count, col_flat),
                )
            } else {
                crate::state::profile_debug_stats::record(|stats| {
                    stats.local_packed_frame_batches += 2;
                    stats.local_packed_frame_values += (row_count + col_count) * bond_dim;
                });
                (
                    row_input_frames.into_candidate_by_bond_matrix(),
                    col_input_frames.into_bond_by_candidate_matrix(),
                )
            };
            #[cfg(not(test))]
            let row_candidate_matrix = row_input_frames.into_candidate_by_bond_matrix();
            #[cfg(not(test))]
            let col_bond_matrix = col_input_frames.into_bond_by_candidate_matrix();
            let (row_candidate_matrix, col_bond_matrix) =
                if retained.rows.is_empty() && retained.cols.is_empty() {
                    (row_candidate_matrix, col_bond_matrix)
                } else {
                    append_retained_frames(
                        frames,
                        input,
                        forward,
                        reverse,
                        retained,
                        row_candidate_matrix,
                        col_bond_matrix,
                    )?
                };
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.local_frame_pack += pack_started.elapsed();
            });
            #[cfg(test)]
            let matmul_started = std::time::Instant::now();
            // [AI Supplied] Keep the diagnostic A/B switch in tests while
            // production always consumes these short-lived matrices.
            #[cfg(test)]
            let product_result =
                if std::env::var("T4A_TREEACI_USE_OWNED_LOCAL_MATMUL").as_deref() == Ok("1") {
                    exec.mat_mul_owned(row_candidate_matrix, col_bond_matrix)
                } else {
                    exec.mat_mul(&row_candidate_matrix, &col_bond_matrix)
                };
            #[cfg(not(test))]
            let product_result = exec.mat_mul_owned(row_candidate_matrix, col_bond_matrix);
            let product = product_result.map_err(|error| TreeAciError::Numerical {
                message: error.to_string(),
            })?;
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.local_frame_matmul += matmul_started.elapsed();
            });
            #[cfg(test)]
            let scatter_started = std::time::Instant::now();
            for col in 0..col_count {
                for row in 0..row_count {
                    let point = row + row_count * col;
                    input_values[input + inputs.len() * point] = product[[row, col]];
                }
            }
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.local_frame_scatter += scatter_started.elapsed();
            });
        }
    }
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.local_input_frames += input_frames_started.elapsed();
    });
    Ok(input_values)
}

/// Materializes the candidates of a planned local matrix and evaluates the
/// operator on every point, returning `(rows, columns, values)` with the
/// values column-major.
///
/// # Errors
///
/// Propagates [`local_input_values`] and operator failures.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_local_matrix<T, V, F>(
    inputs: &[TreeTN<IdxTensor, V>],
    problem: &PreparedTreeProblem<V>,
    candidates: &CandidateSets,
    frames: &InputFrameStore<T>,
    plan: &LocalMatrixPlan,
    retained: &RetainedPivots,
    operator: &mut F,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<(Vec<ComponentSample>, Vec<ComponentSample>, Vec<T>)>
where
    T: TreeAciScalar,
    V: TreeAciNode,
    F: for<'batch> FnMut(TreeElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    let point_count = plan.point_count;
    let mut row_candidates =
        materialize_candidates(problem, candidates, plan.forward, plan.grid_row_count);
    let mut col_candidates =
        materialize_candidates(problem, candidates, plan.reverse, plan.grid_col_count);
    let input_values = local_input_values(
        inputs,
        problem,
        frames,
        plan,
        &row_candidates,
        &col_candidates,
        retained,
        exec,
    )?;
    row_candidates.extend(retained.rows.iter().map(|(_, sample)| sample.clone()));
    col_candidates.extend(retained.cols.iter().map(|(_, sample)| sample.clone()));
    let batch = TreeElementwiseBatch::new(&input_values, inputs.len(), point_count)?;
    let mut local_values = vec![T::default(); point_count];
    #[cfg(test)]
    let operator_started = std::time::Instant::now();
    operator(batch, &mut local_values)?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.operator += operator_started.elapsed();
    });
    Ok((row_candidates, col_candidates, local_values))
}

/// Bytes of `max_working_bytes` that stay live for the whole candidate-frame
/// phase of one edge update.
///
/// This is the reservation the candidate-frame kernels are told about, so that
/// an arbitrary-degree edge whose batched cross fits the budget on its own,
/// but not once these buffers are counted, degrades to the scalar route on
/// both sides of the contract instead of being refused by the pre-flight and
/// then batched anyway by the kernel (#726). It is also the constant part of
/// the pre-flight charge, so both uses read the same rule from one place.
///
/// # Arguments
///
/// * `input_value_elements` - one per input per point, all live at once.
/// * `point_count` - the one point-sized output/product buffer that coexists
///   with the input values.
/// * `row_count`, `col_count`, `max_cut_rank` - the packed candidate frames of
///   both sides, counted twice because a side's candidate vectors and their
///   packed BLAS matrix coexist for one input at a time. Other inputs are
///   streamed and dropped.
///
/// # Errors
///
/// Returns [`TreeAciError::SizeOverflow`] when the charge does not fit `usize`.
pub(crate) fn reserved_working_bytes<T: TreeAciScalar>(
    input_value_elements: usize,
    point_count: usize,
    row_count: usize,
    col_count: usize,
    max_cut_rank: usize,
) -> Result<usize> {
    let candidate_frame_elements = row_count
        .checked_add(col_count)
        .and_then(|count| count.checked_mul(max_cut_rank))
        .and_then(|count| count.checked_mul(2))
        .ok_or(TreeAciError::SizeOverflow {
            context: "candidate frame working elements",
        })?;
    input_value_elements
        .checked_add(point_count)
        .and_then(|count| count.checked_add(candidate_frame_elements))
        .and_then(|count| count.checked_mul(size_of::<T>()))
        .ok_or(TreeAciError::SizeOverflow {
            context: "local update working elements",
        })
}

/// Appends the stored frames of the retained pivots to one input's packed
/// candidate frames: rows below the `grid x bond` row matrix, columns after
/// the `bond x grid` column matrix.
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] when a retained sample has no
/// stored frame or its frame length disagrees with the packed bond dimension.
#[allow(clippy::too_many_arguments)]
fn append_retained_frames<T: TreeAciScalar>(
    frames: &InputFrameStore<T>,
    input: usize,
    forward: DirectedEdgeId,
    reverse: DirectedEdgeId,
    retained: &RetainedPivots,
    rows: Matrix<T>,
    cols: Matrix<T>,
) -> Result<(Matrix<T>, Matrix<T>)> {
    let bond_dim = rows.ncols();
    let row_frames = retained
        .rows
        .iter()
        .map(|&(sample, _)| frames.sample_frame(input, forward, sample))
        .collect::<Result<Vec<_>>>()?;
    let col_frames = retained
        .cols
        .iter()
        .map(|&(sample, _)| frames.sample_frame(input, reverse, sample))
        .collect::<Result<Vec<_>>>()?;
    if cols.nrows() != bond_dim
        || row_frames
            .iter()
            .chain(&col_frames)
            .any(|frame| frame.len() != bond_dim)
    {
        return Err(TreeAciError::InternalInvariant {
            message: "a retained pivot's stored frame disagrees with the packed bond dimension",
        });
    }
    let grid_rows = rows.nrows();
    let total_rows = grid_rows + row_frames.len();
    let grid_values = rows.into_col_major_vec();
    let mut row_values = Vec::with_capacity(total_rows * bond_dim);
    for bond in 0..bond_dim {
        row_values.extend_from_slice(&grid_values[bond * grid_rows..(bond + 1) * grid_rows]);
        row_values.extend(row_frames.iter().map(|frame| frame[bond]));
    }
    let total_cols = cols.ncols() + col_frames.len();
    let mut col_values = cols.into_col_major_vec();
    col_values.reserve(col_frames.len() * bond_dim);
    for frame in &col_frames {
        col_values.extend_from_slice(frame);
    }
    Ok((
        Matrix::from_col_major_vec(total_rows, bond_dim, row_values),
        Matrix::from_col_major_vec(bond_dim, total_cols, col_values),
    ))
}

/// Cuts LUCI factors over the grid and the retained pivots back to the grid:
/// the first `grid_rows` rows of `left` and the first `grid_cols` columns of
/// `right`. Every factor row (column) depends only on its own matrix row
/// (column), so the restriction is the factorization of the grid with the
/// same pivots, whichever side they were chosen from.
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] when a factor has fewer rows or
/// columns than the grid.
fn restrict_to_grid<T: TreeAciScalar>(
    left: Matrix<T>,
    right: Matrix<T>,
    grid_rows: usize,
    grid_cols: usize,
) -> Result<(Matrix<T>, Matrix<T>)> {
    let rank = left.ncols();
    if left.nrows() < grid_rows || right.ncols() < grid_cols || right.nrows() != rank {
        return Err(TreeAciError::InternalInvariant {
            message: "local factors are smaller than the candidate grid",
        });
    }
    let left = if left.nrows() == grid_rows {
        left
    } else {
        let rows = left.nrows();
        let values = left.as_col_major_slice();
        let mut kept = Vec::with_capacity(grid_rows * rank);
        for col in 0..rank {
            kept.extend_from_slice(&values[col * rows..col * rows + grid_rows]);
        }
        Matrix::from_col_major_vec(grid_rows, rank, kept)
    };
    let right = if right.ncols() == grid_cols {
        right
    } else {
        let mut values = right.into_col_major_vec();
        values.truncate(rank * grid_cols);
        Matrix::from_col_major_vec(rank, grid_cols, values)
    };
    Ok((left, right))
}

/// Rank-one factors that approximate a negligible local matrix by zero while
/// keeping the interpolative form of the nonzero-rank factors.
///
/// A LUCI factorization that selects no pivot (every sampled entry is zero, or
/// below the factorization's pivot floor) still has to commit a rank-one bond
/// with the pivot pair `(0, 0)`. Rank-`r` LUCI factors are interpolative: with
/// `left_orthogonal` the left factor is `A[:, J] A[I, J]^-1`, whose pivot rows
/// form the identity, and otherwise the right factor carries the identity on
/// the pivot columns. The zero approximation keeps that identity on its single
/// pivot and puts the zero in the other factor. An all-zero interpolating
/// factor would instead break the pivot basis of the committed bond: its axis
/// would no longer evaluate to the retained candidate on the interpolating
/// side, and a later commit that reads the bond writes its cores on the
/// assumption that it does.
///
/// # Arguments
///
/// * `row_count`, `col_count` - local matrix shape; both must be nonzero.
/// * `left_orthogonal` - which factor carries the pivot identity, as in
///   [`RrLUOptions::left_orthogonal`].
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] for an empty local matrix,
/// which has no pivot `(0, 0)` to select.
fn zero_rank_one_skeleton<T: TreeAciScalar>(
    row_count: usize,
    col_count: usize,
    left_orthogonal: bool,
) -> Result<(Matrix<T>, Matrix<T>)> {
    if row_count == 0 || col_count == 0 {
        return Err(TreeAciError::InternalInvariant {
            message: "an empty local matrix has no pivot to keep",
        });
    }
    let mut left = Matrix::zeros(row_count, 1);
    let mut right = Matrix::zeros(1, col_count);
    if left_orthogonal {
        left[[0, 0]] = T::one();
    } else {
        right[[0, 0]] = T::one();
    }
    Ok((left, right))
}

fn select_pivot_samples(
    indices: Vec<usize>,
    candidates: &[ComponentSample],
) -> Result<Vec<ComponentSample>> {
    indices
        .into_iter()
        .map(|index| {
            candidates
                .get(index)
                .cloned()
                .ok_or(TreeAciError::InternalInvariant {
                    message: "LUCI returned a pivot index outside the candidate matrix",
                })
        })
        .collect()
}

struct CandidateLayout {
    count: usize,
    bytes: usize,
}

fn candidate_layout<V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    candidate_sets: &CandidateSets,
    edge: DirectedEdgeId,
    resource: &'static str,
    limit: usize,
) -> Result<CandidateLayout> {
    let count =
        side_candidate_count(problem, candidate_sets, edge)?.ok_or(TreeAciError::SizeOverflow {
            context: "candidate count",
        })?;
    enforce_limit(resource, count, limit)?;
    let directed = &problem.directed_edges[edge];
    let bytes = directed
        .incoming_to_from
        .len()
        .checked_mul(size_of::<(DirectedEdgeId, crate::samples::SampleId)>())
        .and_then(|pairs| pairs.checked_add(size_of::<ComponentSample>()))
        .and_then(|record| record.checked_mul(count))
        .ok_or(TreeAciError::SizeOverflow {
            context: "candidate metadata bytes",
        })?;
    Ok(CandidateLayout { count, bytes })
}

/// The number of component samples on one side of `edge`'s local matrix:
/// the source node's local dimension times the sizes of the candidate sets of
/// its other incoming bonds. `None` when that product overflows `usize`.
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] for an unknown source node or
/// a missing or empty incoming candidate set.
pub(crate) fn side_candidate_count<V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    candidate_sets: &CandidateSets,
    edge: DirectedEdgeId,
) -> Result<Option<usize>> {
    let directed = &problem.directed_edges[edge];
    let node =
        *problem
            .node_positions
            .get(&directed.from)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate source has no prepared node position",
            })?;
    let mut count = problem.physical[node].local_dim;
    for incoming in &directed.incoming_to_from {
        let ids = candidate_sets
            .ids
            .get(*incoming)
            .ok_or(TreeAciError::InternalInvariant {
                message: "candidate incoming edge has no candidate set",
            })?;
        if ids.is_empty() {
            return Err(TreeAciError::InternalInvariant {
                message: "candidate incoming edge has an empty candidate set",
            });
        }
        let Some(product) = count.checked_mul(ids.len()) else {
            return Ok(None);
        };
        count = product;
    }
    Ok(Some(count))
}

/// The component samples of one side of `edge`'s local matrix: the source
/// node's local coordinate times the candidate sets of its other incoming
/// bonds, in the order of the local matrix (local coordinate fastest, then the
/// incoming bonds in `incoming_to_from` order).
///
/// # Errors
///
/// Returns [`TreeAciError::ResourceLimit`] when the count exceeds `limit`
/// (reported as `resource`), [`TreeAciError::SizeOverflow`] when it
/// overflows, and [`TreeAciError::InternalInvariant`] for an unknown node or
/// an empty incoming candidate set.
pub(crate) fn enumerate_candidates<V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    candidate_sets: &CandidateSets,
    edge: DirectedEdgeId,
    resource: &'static str,
    limit: usize,
) -> Result<Vec<ComponentSample>> {
    let layout = candidate_layout(problem, candidate_sets, edge, resource, limit)?;
    Ok(materialize_candidates(
        problem,
        candidate_sets,
        edge,
        layout.count,
    ))
}

fn materialize_candidates<V: TreeAciNode>(
    problem: &PreparedTreeProblem<V>,
    candidate_sets: &CandidateSets,
    edge: DirectedEdgeId,
    count: usize,
) -> Vec<ComponentSample> {
    let directed = &problem.directed_edges[edge];
    // The layout validated this source and every incoming candidate set.
    let node = problem.node_positions[&directed.from];
    let mut candidates = Vec::with_capacity(count);
    for encoded in 0..count {
        let mut quotient = encoded;
        let local_coordinate = quotient % problem.physical[node].local_dim;
        quotient /= problem.physical[node].local_dim;
        let mut incoming_samples = Vec::with_capacity(directed.incoming_to_from.len());
        for incoming in &directed.incoming_to_from {
            let ids = &candidate_sets.ids[*incoming];
            incoming_samples.push((*incoming, ids[quotient % ids.len()]));
            quotient /= ids.len();
        }
        candidates.push(ComponentSample {
            local_coordinate,
            incoming: incoming_samples,
        });
    }
    candidates
}

#[cfg(test)]
mod tests;
