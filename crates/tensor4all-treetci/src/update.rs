use crate::evaluation::BatchExecution;
use crate::{
    assemble::MultiIndex,
    batch::{collect_chunks, EVALUATION_CHUNK_POINTS},
    PivotCandidateProposer, TreeTCI2, TreeTciEdge,
};
use anyhow::{ensure, Result};
use tensor4all_core::{rrlu_pivots, MatrixLuciScalar as Scalar, RrLUOptions, RrLUPivots};
use tensor4all_core::{ColMajorArray, CommonScalar};
use tensor4all_tensorbackend::{FullPivLuScalar, Matrix};

#[cfg(test)]
use crate::DefaultProposer;

/// Update one edge bipartition using a batch evaluator and a pivot-candidate proposer.
///
/// Evaluates the function at candidate pivot points for one edge bipartition,
/// then selects pivots via a selection-only rank-revealing LU decomposition.
/// The selected pivots are stored back into `state.ijset`.
///
/// This is a low-level building block; prefer [`optimize_default`](crate::optimize_default)
/// or [`crossinterpolate2`](crate::crossinterpolate2) for typical usage.
pub(crate) fn update_edge<T, P, R>(
    state: &mut TreeTCI2<T>,
    edge: TreeTciEdge,
    execution: &mut dyn BatchExecution<T>,
    options: &RrLUOptions,
    proposer: &P,
    rng: &mut R,
) -> Result<RrLUPivots>
where
    T: Scalar + CommonScalar + FullPivLuScalar,
    P: PivotCandidateProposer,
    R: rand::Rng + ?Sized,
{
    let (left_key, right_key) = state.graph.subregion_vertices(edge)?;
    let (left_candidates, right_candidates) = proposer.candidates_with_rng(state, edge, rng)?;
    if left_candidates.is_empty() || right_candidates.is_empty() {
        return Err(anyhow::anyhow!(
            "proposer returned empty candidate list for edge {edge:?}",
        ));
    }
    let values = evaluate_candidate_matrix(
        state.local_dims.len(),
        &left_key,
        &left_candidates,
        &right_key,
        &right_candidates,
        &state.local_dims,
        execution,
        EVALUATION_CHUNK_POINTS,
    )?;

    for value in &values {
        state.max_sample_value = state.max_sample_value.max(CommonScalar::abs_val(*value));
    }

    // `evaluate_candidate_matrix` already returns column-major data with
    // `left_candidates.len()` rows, so this hands over the buffer as-is. The
    // selection-only path consumes it and never assembles L/U factors; pivot
    // selection needs no execution context.
    let matrix = Matrix::from_col_major_vec(left_candidates.len(), right_candidates.len(), values);
    let selection = rrlu_pivots(matrix, Some(options.clone()))?;

    // The LU can select zero pivots when the sampled submatrix is numerically
    // zero (the function underflows in a subdomain). Keep at least one index
    // so the stored pivot sets never become empty and the state stays
    // materializable; the resulting rank-1 zero core is the correct
    // approximation of a zero subdomain. Candidate lists are validated
    // non-empty above.
    let row_indices = if selection.row_indices.is_empty() {
        vec![0]
    } else {
        selection.row_indices.clone()
    };
    let col_indices = if selection.col_indices.is_empty() {
        vec![0]
    } else {
        selection.col_indices.clone()
    };

    // Build ColMajorArray from selected pivot indices
    let n_left_sites = left_key.as_slice().len();
    let n_right_sites = right_key.as_slice().len();

    let left_len = n_left_sites
        .checked_mul(row_indices.len())
        .ok_or_else(|| anyhow::anyhow!("selected left pivot data size overflowed usize"))?;
    let mut left_data = Vec::with_capacity(left_len);
    for &row in &row_indices {
        let candidate = left_candidates
            .get(row)
            .ok_or_else(|| anyhow::anyhow!("selected left pivot row {row} is out of bounds"))?;
        left_data.extend_from_slice(candidate);
    }
    let left_arr = ColMajorArray::new(left_data, vec![n_left_sites, row_indices.len()])?;
    state.ijset.insert(left_key.clone(), left_arr);

    let right_len = n_right_sites
        .checked_mul(col_indices.len())
        .ok_or_else(|| anyhow::anyhow!("selected right pivot data size overflowed usize"))?;
    let mut right_data = Vec::with_capacity(right_len);
    for &col in &col_indices {
        let candidate = right_candidates
            .get(col)
            .ok_or_else(|| anyhow::anyhow!("selected right pivot column {col} is out of bounds"))?;
        right_data.extend_from_slice(candidate);
    }
    let right_arr = ColMajorArray::new(right_data, vec![n_right_sites, col_indices.len()])?;
    state.ijset.insert(right_key.clone(), right_arr);

    let last_error = selection.pivot_errors.last().copied().unwrap_or(0.0);
    state.update_bond_error(edge, last_error);
    // A unit endpoint has no local variation with which to probe beyond
    // its neighboring pivots. Exhausting that side forces a zero residual
    // at any rank (#1352), just as a single candidate does at rank one
    // (#1153). Physical endpoints retain the ordinary sampled stopping
    // criterion: their local expansion may legitimately be fully represented.
    let rank = row_indices.len();
    let candidates_exhausted = (rank == left_candidates.len()
        && (rank == 1 || state.local_dims[edge.u()] == 1))
        || (rank == right_candidates.len() && (rank == 1 || state.local_dims[edge.v()] == 1));
    let unmeasured = candidates_exhausted
        && subtree_has_more_configurations(&state.local_dims, &left_key, rank)
        && subtree_has_more_configurations(&state.local_dims, &right_key, rank);
    if unmeasured {
        state.unmeasured_bonds.insert(edge);
    } else {
        state.unmeasured_bonds.remove(&edge);
    }
    state.update_pivot_errors(&selection.pivot_errors);

    Ok(selection)
}

/// Whether a subtree's full configuration count exceeds the stored rank.
fn subtree_has_more_configurations(
    local_dims: &[usize],
    key: &crate::SubtreeKey,
    rank: usize,
) -> bool {
    // Dimensions are nonzero and keys are graph-owned. Overflow means the
    // configuration count exceeds every representable rank; no allocation
    // or enumeration of the full subtree is needed.
    key.as_slice()
        .iter()
        .try_fold(1usize, |count, &site| count.checked_mul(local_dims[site]))
        .is_none_or(|count| count > rank)
}

/// Update one edge using the default proposer.
///
/// Convenience wrapper around [`update_edge`] that uses [`DefaultProposer`].
#[cfg(test)]
pub(crate) fn update_edge_default<T, F>(
    state: &mut TreeTCI2<T>,
    edge: TreeTciEdge,
    mut evaluate: F,
    options: &RrLUOptions,
) -> Result<RrLUPivots>
where
    T: Scalar + CommonScalar + FullPivLuScalar,
    F: FnMut(crate::GlobalIndexBatch<'_>) -> Result<Vec<T>>,
{
    use crate::evaluation::Compatibility;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    let mut execution = Compatibility::new(&mut evaluate);
    update_edge(
        state,
        edge,
        &mut execution,
        options,
        &DefaultProposer,
        &mut rng,
    )
}

/// Evaluate the function on the full `I x J` candidate matrix for one edge.
///
/// Returns the values in column-major order with `left_candidates.len()` rows.
///
/// The global points are written straight into a contiguous batch buffer by the
/// execution, once per entry it has to evaluate. Assembling them as individual
/// `Vec<usize>` points instead and packing those into a batch costs one heap
/// allocation and one extra full copy per matrix *entry*, and re-validating per
/// point checks the bipartition `n_left * n_right` times over -- at a branching
/// vertex that is O(10^7) allocations for a single edge update. The bipartition
/// is a property of the two subtree keys, so it is checked once up front
/// instead.
///
/// A memoizing execution looks the entries up by the cache's own keys built from
/// the two sides, so it assembles a point only for the entries that miss; the
/// chunking below is the caller's, because the cache does not own the policy
/// that bounds this scratch buffer.
///
/// The entries are evaluated in calls of at most `chunk_points` entries (one
/// call for the whole matrix when a structured evaluator runs without a memo), so the
/// point buffer stays bounded by `n_sites * chunk_points` rather than
/// `n_sites * n_left * n_right` (gigabytes at a branching vertex).
/// The values, and their order, do not depend on `chunk_points`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_candidate_matrix<T>(
    n_sites: usize,
    left_key: &crate::SubtreeKey,
    left_candidates: &[MultiIndex],
    right_key: &crate::SubtreeKey,
    right_candidates: &[MultiIndex],
    local_dims: &[usize],
    execution: &mut dyn BatchExecution<T>,
    chunk_points: usize,
) -> Result<Vec<T>>
where
    T: Scalar + CommonScalar + FullPivLuScalar,
{
    let left_sites = left_key.as_slice();
    let right_sites = right_key.as_slice();

    let mut assigned = vec![false; n_sites];
    for &site in left_sites.iter().chain(right_sites.iter()) {
        ensure!(
            site < n_sites,
            "site {} is out of bounds for {} sites",
            site,
            n_sites
        );
        ensure!(!assigned[site], "site {} was assigned more than once", site);
        assigned[site] = true;
    }
    ensure!(
        assigned.iter().all(|&seen| seen),
        "global point assembly left some sites unassigned"
    );

    // Every candidate must match its own side's subtree key length, and every
    // coordinate must lie within the site's local dimension. The two sides are
    // validated separately (rather than inferring the side from the candidate
    // length): a malformed candidate whose length coincides with the *other*
    // side's key would otherwise pass validation and then silently leave part
    // of its point at zero in the fill loop below. Coordinates are validated
    // at this public boundary so a caller-supplied proposer cannot submit
    // out-of-domain indices.
    for (side, (candidates, sites)) in [
        ("left", (left_candidates, left_sites)),
        ("right", (right_candidates, right_sites)),
    ] {
        for candidate in candidates {
            ensure!(
                candidate.len() == sites.len(),
                "subtree key of length {} cannot be filled from {side} multi-index of length {}",
                sites.len(),
                candidate.len()
            );
            for (&site, &value) in sites.iter().zip(candidate.iter()) {
                ensure!(
                    value < local_dims[site],
                    "{side} candidate value {value} out of range for site {site} with local dimension {}",
                    local_dims[site]
                );
            }
        }
    }

    ensure!(n_sites > 0, "at least one site is required");
    let n_left = left_candidates.len();
    let n_right = right_candidates.len();
    let n_points = n_left.checked_mul(n_right).ok_or_else(|| {
        anyhow::anyhow!("candidate matrix shape {n_left} x {n_right} overflows usize")
    })?;
    let left = (left_sites, left_candidates);
    let right = (right_sites, right_candidates);
    // One key per side (or one point buffer) for the whole matrix; the chunks
    // below only address entries.
    let mut sides = execution.candidate_sides(left, right)?;
    // A structured evaluator without a memo gets the whole matrix as one
    // `All` request: it blocks internally, so its own scratch bound governs
    // memory, not this chunk size. A request that falls back to points
    // assembles at most `EVALUATION_CHUNK_POINTS` of them at a time.
    let chunk_points = if execution.serves_candidates()
        && matches!(sides, crate::evaluation::CandidateSides::Points { .. })
    {
        crate::batch::checked_batch_len(n_sites, n_points.min(EVALUATION_CHUNK_POINTS))?;
        n_points
    } else {
        chunk_points
    };
    collect_chunks(
        n_points,
        chunk_points,
        "candidate-matrix entries",
        |start, count| {
            execution.call_candidate_entries(&mut sides, n_sites, left, right, start, count)
        },
    )
}

#[cfg(test)]
mod tests;
