//! Atomic proposal and commit of one directed edge update.

use tensor4all_core::{DynIndex, IdxTensor, IndexLike};

use crate::{
    local_update::{materialize_and_factor_edge, LocalUpdateResult, RetainedPivots},
    problem::DirectedEdgeId,
    state::TreeAciState,
    unit_vertex::expand_unit_vertices,
    Result, TreeAciError, TreeAciNode, TreeAciOptions, TreeAciScalar, TreeElementwiseBatch,
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EdgeCommitReport {
    pub(crate) forward: DirectedEdgeId,
    pub(crate) new_rank: usize,
    pub(crate) pivot_error: f64,
    pub(crate) sampled_scale: f64,
    pub(crate) evaluated_points: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_edge_transaction<T, V, F>(
    state: &mut TreeAciState<'_, T, V>,
    forward: DirectedEdgeId,
    options: &TreeAciOptions<V>,
    left_orthogonal: bool,
    rank_hysteresis: bool,
    operator: &mut F,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<EdgeCommitReport>
where
    T: TreeAciScalar,
    V: TreeAciNode,
    F: for<'batch> FnMut(TreeElementwiseBatch<'batch, T>, &mut [T]) -> Result<()>,
{
    #[cfg(test)]
    let proposal_started = std::time::Instant::now();
    let previous_rank = if rank_hysteresis {
        Some(
            *state
                .edge_ranks
                .get(forward / 2)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "edge update references an unknown edge rank",
                })?,
        )
    } else {
        None
    };
    // Across a unit vertex or locally fixed junction, the commit reads an
    // expanded candidate set for this proposal (#1435), then cuts it back.
    let expansion = expand_unit_vertices(state, forward, options, exec)?;
    let committed = retained_pivots(state, forward, options)
        .and_then(|retained| {
            materialize_and_factor_edge(
                state.inputs,
                &state.problem,
                &state.candidates,
                &state.input_frames,
                forward,
                options,
                left_orthogonal,
                previous_rank,
                &retained,
                operator,
                exec,
            )
        })
        .and_then(|proposal| {
            #[cfg(test)]
            crate::state::profile_debug_stats::record(|stats| {
                stats.proposals += proposal_started.elapsed();
            });
            commit_edge_proposal(state, forward, proposal, exec)
        });
    match (committed, expansion) {
        (Ok(report), Some(expansion)) => {
            expansion.finish(state);
            Ok(report)
        }
        (Err(error), Some(expansion)) => Err(error.after_rollback(expansion.abandon(state))),
        (committed, None) => committed,
    }
}

/// The current pivots of `forward`'s edge that its local matrix grid does not
/// already hold, as extra rows (samples of `forward`) and columns (samples of
/// its reverse), or none when [`TreeAciOptions::retain_pivots`] is off (#1273).
///
/// A pivot sample is in the grid exactly when each of its incoming samples is
/// in the current candidate set of that incoming edge; its local coordinate is
/// always in range. The test reads `state.candidates` as this update will, so
/// it must run after any unit-vertex expansion.
///
/// # Errors
///
/// Returns [`TreeAciError::InternalInvariant`] for an unknown edge or a pivot
/// that its directed arena does not retain.
pub(crate) fn retained_pivots<T: TreeAciScalar, V: TreeAciNode>(
    state: &TreeAciState<'_, T, V>,
    forward: DirectedEdgeId,
    options: &TreeAciOptions<V>,
) -> Result<RetainedPivots> {
    if !options.retain_pivots {
        return Ok(RetainedPivots::default());
    }
    let reverse = state
        .problem
        .directed_edges
        .get(forward)
        .ok_or(TreeAciError::InternalInvariant {
            message: "pivot retention references an unknown directed edge",
        })?
        .reverse;
    let edge_number = forward / 2;
    if state.pivots.per_edge.get(edge_number).is_none() {
        return Err(TreeAciError::InternalInvariant {
            message: "pivot retention references an edge without pivot pairs",
        });
    }
    let (row_ids, col_ids) = if forward.is_multiple_of(2) {
        (
            state.pivots.forward_ids(edge_number),
            state.pivots.reverse_ids(edge_number),
        )
    } else {
        (
            state.pivots.reverse_ids(edge_number),
            state.pivots.forward_ids(edge_number),
        )
    };
    let outside_grid = |side: DirectedEdgeId, ids: Vec<crate::samples::SampleId>| {
        let incoming_sets =
            state.problem.directed_edges[side]
                .incoming_to_from
                .iter()
                .map(|&incoming| {
                    let ids = state.candidates.ids.get(incoming).ok_or(
                        TreeAciError::InternalInvariant {
                            message: "candidate sets are missing an incoming directed edge",
                        },
                    )?;
                    Ok((
                        incoming,
                        ids.iter()
                            .copied()
                            .collect::<std::collections::HashSet<_>>(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
        let mut kept = Vec::new();
        for id in ids {
            let sample = state.sample_arena.record(side, id)?;
            let in_grid = sample.incoming.iter().all(|(edge, child)| {
                incoming_sets
                    .iter()
                    .any(|(incoming, set)| incoming == edge && set.contains(child))
            });
            if !in_grid {
                kept.push((id, sample.clone()));
            }
        }
        Ok::<_, TreeAciError>(kept)
    };
    Ok(RetainedPivots {
        rows: outside_grid(forward, row_ids)?,
        cols: outside_grid(reverse, col_ids)?,
    })
}

fn commit_edge_proposal<T: TreeAciScalar, V: TreeAciNode>(
    state: &mut TreeAciState<'_, T, V>,
    forward: DirectedEdgeId,
    proposal: LocalUpdateResult<T>,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<EdgeCommitReport> {
    let LocalUpdateResult {
        row_samples,
        col_samples,
        left,
        right,
        pivot_errors,
        sampled_scale,
        row_count,
        col_count,
        ..
    } = proposal;
    let directed =
        state
            .problem
            .directed_edges
            .get(forward)
            .ok_or(TreeAciError::InternalInvariant {
                message: "edge proposal references an unknown directed edge",
            })?;
    let reverse = directed.reverse;
    let new_rank = left.ncols();
    let evaluated_points = row_count
        .checked_mul(col_count)
        .ok_or(TreeAciError::SizeOverflow {
            context: "edge evaluated point count",
        })?;
    if right.nrows() != new_rank || row_samples.len() != new_rank || col_samples.len() != new_rank {
        return Err(TreeAciError::InternalInvariant {
            message: "edge proposal factors and selected samples disagree on rank",
        });
    }
    let edge_number = forward / 2;
    if state.edge_ranks.get(edge_number).is_none()
        || state.algebraic_edge_bounds.get(edge_number).is_none()
        || state.edge_errors.get(edge_number).is_none()
        || state.edge_scales.get(edge_number).is_none()
        || state.residual_revisions.get(edge_number).is_none()
        || state.pivots.per_edge.get(edge_number).is_none()
        || state.candidates.ids.get(forward).is_none()
        || state.candidates.ids.get(reverse).is_none()
    {
        return Err(TreeAciError::InternalInvariant {
            message: "edge proposal state metadata is incomplete",
        });
    }

    let next_generation = state
        .generation
        .checked_add(1)
        .ok_or(TreeAciError::SizeOverflow {
            context: "tree ACI state generation",
        })?;
    let next_output_revision =
        state
            .output_revision
            .checked_add(1)
            .ok_or(TreeAciError::SizeOverflow {
                context: "tree ACI output revision",
            })?;
    #[cfg(test)]
    let output_started = std::time::Instant::now();
    #[cfg(test)]
    let clone_started = std::time::Instant::now();
    let mut proposed_output = state.output.clone();
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_clone += clone_started.elapsed();
    });
    #[cfg(test)]
    let replace_started = std::time::Instant::now();
    replace_edge_cores(
        &mut proposed_output,
        &state.problem,
        &state.candidates,
        forward,
        left,
        right,
        exec,
    )?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_replace += replace_started.elapsed();
        stats.output_staging += output_started.elapsed();
    });
    let checkpoint = state.sample_arena.checkpoint();
    let staged = (|| -> Result<_> {
        #[cfg(test)]
        let samples_started = std::time::Instant::now();
        let left_ids = row_samples
            .into_iter()
            .map(|sample| {
                state
                    .sample_arena
                    .intern_component(&state.problem, forward, sample)
            })
            .collect::<Result<Vec<_>>>()?;
        let right_ids = col_samples
            .into_iter()
            .map(|sample| {
                state
                    .sample_arena
                    .intern_component(&state.problem, reverse, sample)
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(test)]
        crate::state::profile_debug_stats::record(|stats| {
            stats.sample_staging += samples_started.elapsed();
        });
        #[cfg(test)]
        let frames_started = std::time::Instant::now();
        let frames =
            state
                .input_frames
                .extend(state.inputs, &state.problem, &state.sample_arena, exec)?;
        #[cfg(test)]
        crate::state::profile_debug_stats::record(|stats| {
            stats.frame_extension += frames_started.elapsed();
        });
        Ok((left_ids, right_ids, frames))
    })();
    let (left_ids, right_ids, proposed_frames) = match staged {
        Ok(staged) => staged,
        Err(error) => return Err(error.after_rollback(state.sample_arena.rollback(checkpoint))),
    };

    // The commit rule: pivot pairs set the bond rank and own `P_e`, while the
    // candidate sets are *replaced* by the same selections so that neighbouring
    // edges see them. Replacement rather than union is what keeps candidate
    // growth bounded without an eviction policy, mirroring train ACI rebuilding
    // its frames from the selected pivots.
    //
    // `state.candidates`/`state.pivots` are mutated in place rather than
    // cloned-then-swapped: every step above this point that could fail (the
    // `staged` closure) has already returned, so nothing below can fail and a
    // clone-for-rollback buys no atomicity. These two hold one entry list per
    // directed edge (`CandidateSets::ids`, `PivotPairs::per_edge`), each up to
    // `max_bond_dim` long, so cloning them here was O(edges * bond_dim) of
    // pure waste on every single edge commit.
    state.candidates.ids[forward] = left_ids.clone();
    state.candidates.ids[reverse] = right_ids.clone();
    state.candidates.generation = next_generation;

    let pivot_pairs = if forward.is_multiple_of(2) {
        left_ids.into_iter().zip(right_ids).collect()
    } else {
        right_ids.into_iter().zip(left_ids).collect()
    };
    state.pivots.set(edge_number, pivot_pairs);

    let pivot_error = pivot_errors.last().copied().unwrap_or(0.0);
    state.output = proposed_output;
    state.input_frames = proposed_frames;
    state.edge_ranks[edge_number] = state.pivots.rank(edge_number);
    state.edge_errors[edge_number] = pivot_error;
    state.edge_scales[edge_number] = proposal.sampled_scale;
    // This residual describes the output this commit leaves; every earlier
    // residual now describes an output whose cores have since changed.
    state.output_revision = next_output_revision;
    state.residual_revisions[edge_number] = Some(next_output_revision);
    state.max_sample_magnitude = state.max_sample_magnitude.max(proposal.sampled_scale);
    state.generation = next_generation;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| stats.commits += 1);
    Ok(EdgeCommitReport {
        forward,
        new_rank,
        pivot_error,
        sampled_scale,
        evaluated_points,
    })
}

fn replace_edge_cores<T: TreeAciScalar, V: TreeAciNode>(
    output: &mut tensor4all_treetn::TreeTN<IdxTensor, V>,
    problem: &crate::problem::PreparedTreeProblem<V>,
    candidates: &crate::samples::CandidateSets,
    forward: DirectedEdgeId,
    left: tensor4all_tensorbackend::Matrix<T>,
    right: tensor4all_tensorbackend::Matrix<T>,
    exec: &mut crate::exec::Exec<'_, '_>,
) -> Result<()> {
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    let directed = &problem.directed_edges[forward];
    let reverse = directed.reverse;
    let new_bond = DynIndex::new_dyn(left.ncols());
    let left_indices = factor_indices(output, problem, forward, Some(new_bond.clone()))?;
    let mut right_indices = vec![new_bond.clone()];
    right_indices.extend(factor_indices(output, problem, reverse, None)?);
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_factor_indices += phase_started.elapsed();
    });
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    let needs_projection = |cut: usize, indices: &[DynIndex], offset: usize| {
        problem.directed_edges[cut]
            .incoming_to_from
            .iter()
            .enumerate()
            .any(|(axis, &child)| candidates.ids[child].len() != indices[offset + axis].dim())
    };
    let left_offset = problem.physical[problem.node_positions[&directed.from]]
        .indices
        .len();
    let right_offset = 1 + problem.physical
        [problem.node_positions[&problem.directed_edges[reverse].from]]
        .indices
        .len();
    let (left_values, right_values) = if needs_projection(forward, &left_indices, left_offset)
        || needs_projection(reverse, &right_indices, right_offset)
    {
        let source_dims = |cut: usize| {
            let edge = &problem.directed_edges[cut];
            let mut dims = problem.physical[problem.node_positions[&edge.from]]
                .dims
                .clone();
            dims.extend(
                edge.incoming_to_from
                    .iter()
                    .map(|&child| candidates.ids[child].len()),
            );
            dims
        };
        let mut left_dims = source_dims(forward);
        left_dims.push(new_bond.dim());
        let mut right_dims = vec![new_bond.dim()];
        right_dims.extend(source_dims(reverse));
        let left_projection = crate::basis_projection::CandidateBasisProjection::new(
            &left_dims,
            &left_indices.iter().map(|i| i.dim()).collect::<Vec<_>>(),
        )?;
        let right_projection = crate::basis_projection::CandidateBasisProjection::new(
            &right_dims,
            &right_indices.iter().map(|i| i.dim()).collect::<Vec<_>>(),
        )?;
        for plan in [&left_projection, &right_projection] {
            crate::problem::enforce_limit(
                "core elements",
                plan.target_len,
                problem.max_core_elements,
            )?;
        }
        if !left_projection.is_identity() || !right_projection.is_identity() {
            let elements = left_projection
                .source_len
                .checked_add(right_projection.source_len)
                .and_then(|n| {
                    n.checked_add(if left_projection.is_identity() {
                        0
                    } else {
                        left_projection.target_len
                    })
                })
                .and_then(|n| {
                    n.checked_add(if right_projection.is_identity() {
                        0
                    } else {
                        right_projection.target_len
                    })
                })
                .ok_or(TreeAciError::SizeOverflow {
                    context: "candidate factor projection peak",
                })?;
            let bytes = elements.checked_mul(std::mem::size_of::<T>()).ok_or(
                TreeAciError::SizeOverflow {
                    context: "candidate factor projection bytes",
                },
            )?;
            crate::problem::enforce_limit("working bytes", bytes, problem.max_working_bytes)?;
        }
        (
            left_projection.project(left.into_col_major_vec())?,
            right_projection.project(right.into_col_major_vec())?,
        )
    } else {
        (left.into_col_major_vec(), right.into_col_major_vec())
    };
    let left_tensor =
        exec.tensor(left_indices, left_values)
            .map_err(|error| TreeAciError::Numerical {
                message: error.to_string(),
            })?;
    let right_tensor =
        exec.tensor(right_indices, right_values)
            .map_err(|error| TreeAciError::Numerical {
                message: error.to_string(),
            })?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_tensor_build += phase_started.elapsed();
    });
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    let graph_edge = output.edge_between(&directed.from, &directed.to).ok_or(
        TreeAciError::InternalInvariant {
            message: "output is missing the committed edge",
        },
    )?;
    let left_node = output
        .node_index(&directed.from)
        .ok_or(TreeAciError::InternalInvariant {
            message: "output is missing the committed source node",
        })?;
    let right_node = output
        .node_index(&directed.to)
        .ok_or(TreeAciError::InternalInvariant {
            message: "output is missing the committed target node",
        })?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_lookup += phase_started.elapsed();
    });
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    output.replace_edge_bond(graph_edge, new_bond)?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_bond_replace += phase_started.elapsed();
    });
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    output.replace_tensor(left_node, left_tensor)?;
    output.replace_tensor(right_node, right_tensor)?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_tensor_replace += phase_started.elapsed();
    });
    #[cfg(test)]
    let phase_started = std::time::Instant::now();
    output.set_edge_ortho_towards(graph_edge, Some(directed.to.clone()))?;
    output.set_canonical_region([directed.to.clone()])?;
    #[cfg(test)]
    crate::state::profile_debug_stats::record(|stats| {
        stats.output_metadata += phase_started.elapsed();
    });
    Ok(())
}

fn factor_indices<V: TreeAciNode>(
    output: &tensor4all_treetn::TreeTN<IdxTensor, V>,
    problem: &crate::problem::PreparedTreeProblem<V>,
    directed_edge: DirectedEdgeId,
    outgoing: Option<DynIndex>,
) -> Result<Vec<DynIndex>> {
    let directed = &problem.directed_edges[directed_edge];
    let node =
        *problem
            .node_positions
            .get(&directed.from)
            .ok_or(TreeAciError::InternalInvariant {
                message: "factor source has no prepared node position",
            })?;
    let mut indices = problem.physical[node].indices.clone();
    for incoming in &directed.incoming_to_from {
        let incoming = &problem.directed_edges[*incoming];
        let edge = output.edge_between(&incoming.from, &incoming.to).ok_or(
            TreeAciError::InternalInvariant {
                message: "output is missing an incoming factor edge",
            },
        )?;
        indices.push(
            output
                .bond_index(edge)
                .ok_or(TreeAciError::InternalInvariant {
                    message: "output incoming factor edge has no bond index",
                })?
                .clone(),
        );
    }
    if let Some(outgoing) = outgoing {
        indices.push(outgoing);
    }
    Ok(indices)
}

#[cfg(test)]
mod tests;
