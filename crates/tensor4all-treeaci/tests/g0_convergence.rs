use crate::g0;

use num_complex::Complex64;
use tensor4all_core::IdxTensor;
use tensor4all_treeaci::{tree_elementwise_batched, TreeAciTermination};

/// Dense G0 on the full `2^(3r)` grid, in the fixture's site order.
fn expected_g0(r: usize, sites: &[tensor4all_core::DynIndex]) -> g0::TestResult<IdxTensor> {
    let values: Vec<_> = (0..1usize << (3 * r))
        .map(|flat| {
            let mut point = [0; 3];
            for bit in 0..r {
                for (var, x) in point.iter_mut().enumerate() {
                    *x = 2 * *x + ((flat >> (3 * bit + var)) & 1);
                }
            }
            g0::exact(r, point[0], point[1], point[2])
        })
        .collect();
    Ok(IdxTensor::from_dense(sites.to_vec(), values)?)
}

#[test]
fn low_temperature_g0_full_grid() -> g0::TestResult<()> {
    for r in [3, 4, 5] {
        for mode in ["cttn", "swap", "nblock"] {
            let (sites, inputs) = g0::fixture(r, mode)?;
            let expected = expected_g0(r, &sites)?;
            let dense_inputs: Vec<Vec<Complex64>> = inputs
                .iter()
                .map(|tree| {
                    Ok(tree
                        .to_dense()?
                        .permute_indices(&sites)?
                        .to_vec::<Complex64>()?)
                })
                .collect::<g0::TestResult<_>>()?;
            let direct = IdxTensor::from_dense(
                sites.clone(),
                (0..dense_inputs[0].len())
                    .map(|i| {
                        1.0 / (Complex64::new(0.5, 0.0)
                            + 2.0 * dense_inputs[0][i]
                            + 2.0 * dense_inputs[1][i]
                            + Complex64::i() * dense_inputs[2][i]
                            - dense_inputs[3][i])
                    })
                    .collect::<Vec<_>>(),
            )?;
            assert!(direct.sub(&expected)?.maxabs()? < 1e-10);
            let options = g0::options();
            let result = tree_elementwise_batched(g0::operator, &inputs, &options)?;
            let error = result.tree.to_dense()?.sub(&expected)?.maxabs()?;
            assert!(
                error <= options.tolerance * options.global_tolerance_margin,
                "r={r}, mode={mode}, max absolute residual={error:e}"
            );
        }
    }
    Ok(())
}

/// #1451: with `min_sweeps = 1` a stop rests on the residuals recorded in
/// one pass. Each was recorded when its edge was committed, and the later
/// commits of the same pass rewrote the output, so before the fix these
/// runs stopped `Converged` with a dense error of 4.73 (about 4,700 times the
/// tolerance): the wrong plane x = 16 lay outside every local matrix the
/// recorded residuals had seen. The stop now re-measures those residuals on
/// the current output and the current local matrices. Seed 1 is the run the
/// diagnosis traced (on `main` before #1450 it stopped after pass 3 at 4.73;
/// since #1450 it no longer reaches that state).
///
/// The assertions are structural: the run converges, its dense error meets
/// the global target, and every pass whose stop was refused re-measured a
/// residual above the tolerance. Which pass, if any, meets a refused stop
/// moves with 1e-15 changes in the cached evaluator's values (the host, the
/// evaluator's centre). Observed history: on `main` at #1835's base, cttn seed
/// 50 and swap seed 16 converged after 4 passes, their pass-3 stop refused at
/// a re-measured residual of 4.730515133088 with no Guard pivot, at dense
/// errors 9.450715517665529e-4 (cttn seeds 1 and 50) and
/// 6.017484583886214e-4 (swap seed 16); with #1838's evaluator, cttn seed 50
/// gave Guard `[5, 5, 1, 0]` and no refused stop on one x86_64 host, at the
/// same dense error.
#[test]
fn one_pass_stop_rereads_residuals_the_later_commits_made_stale() -> g0::TestResult<()> {
    let r = 5;
    for (mode, seed) in [("cttn", 1), ("cttn", 50), ("swap", 16)] {
        let (sites, inputs) = g0::fixture(r, mode)?;
        let expected = expected_g0(r, &sites)?;
        let mut options = g0::options();
        options.tolerance = 1e-3;
        options.rng_seed = seed;
        options.min_sweeps = 1;
        let result = tree_elementwise_batched(g0::operator, &inputs, &options)?;
        let error = result.tree.to_dense()?.sub(&expected)?.maxabs()?;
        let context = format!(
            "{mode} seed {seed}: {:?} after {} passes, max_errors {:?}, Guard {:?}",
            result.termination,
            result.max_ranks.len(),
            result.max_errors,
            result.global_pivots_found
        );
        assert_eq!(
            result.termination,
            TreeAciTermination::Converged,
            "{context}"
        );
        assert!(
            error < options.tolerance * options.global_tolerance_margin,
            "{context}: dense error {error:e}"
        );
        // INVARIANT: with `min_sweeps = 1` the Guard window is the pass
        // itself and rank stability counts at least that pass, so a pass
        // before the last whose Guard found no pivot did not stop only
        // because its residual (re-measured when the recorded ones met the
        // tolerance) is above the tolerance.
        let passes = result.max_errors.len();
        for (pass, (&found, &max_error)) in result
            .global_pivots_found
            .iter()
            .zip(&result.max_errors)
            .enumerate()
            .take(passes.saturating_sub(1))
        {
            if found == 0 {
                assert!(
                    max_error > options.tolerance,
                    "{context}: pass {} did not stop at {max_error:e}",
                    pass + 1
                );
            }
        }
    }
    Ok(())
}

/// #1451, nblock: seed 196 stopped `Converged` with dense error 3.8e-2
/// before the fix. The re-measured residual that refuses the stop sits on an
/// edge already at its algebraic rank bound; re-fitting that edge on its next
/// commit removes it, so the refusal must continue the sweep rather than
/// report `RankLimited` (recomputing the rank-limit flag from the re-measured
/// residuals ended this run `RankLimited` after 7 passes at 1.4e-3).
#[test]
fn refused_stop_at_a_saturated_edge_keeps_sweeping() -> g0::TestResult<()> {
    let r = 5;
    let (sites, inputs) = g0::fixture(r, "nblock")?;
    let expected = expected_g0(r, &sites)?;
    let mut options = g0::options();
    options.tolerance = 1e-3;
    options.rng_seed = 196;
    options.min_sweeps = 1;
    let result = tree_elementwise_batched(g0::operator, &inputs, &options)?;
    let error = result.tree.to_dense()?.sub(&expected)?.maxabs()?;
    assert_eq!(result.termination, TreeAciTermination::Converged);
    assert_eq!(result.max_ranks.len(), 9);
    let dense_error = 1.0964638964815038e-3;
    assert!(
        (error - dense_error).abs() <= 1e-6 * dense_error,
        "dense error {error:e}"
    );
    Ok(())
}

// The r=9 sibling witness was removed by #1977. It used `g0::options()` without
// `retain_pivots`, so the opt-in pivot retention is covered by
// `low_temperature_g0_with_retained_pivots`; its per-edge rank-stability failure
// is covered by `schedule::tests::smaller_cut_growth_blocks_convergence_
// even_when_the_maximum_does_not_grow`, and its tolerance-boundary cycling by
// `rank_hysteresis::tests`, `local_update::tests::hysteresis`, and
// `refused_stop_at_a_saturated_edge_keeps_sweeping`.

/// With pivot retention on (#1273), the G0 runs still converge and meet the
/// same dense error bound as without it.
#[test]
fn low_temperature_g0_with_retained_pivots() -> g0::TestResult<()> {
    let r = 4;
    for mode in ["cttn", "swap", "nblock"] {
        let (sites, inputs) = g0::fixture(r, mode)?;
        let expected = expected_g0(r, &sites)?;
        let options = tensor4all_treeaci::TreeAciOptions {
            retain_pivots: true,
            ..g0::options()
        };
        let result = tree_elementwise_batched(g0::operator, &inputs, &options)?;
        assert_eq!(
            result.termination,
            TreeAciTermination::Converged,
            "mode={mode}"
        );
        let error = result.tree.to_dense()?.sub(&expected)?.maxabs()?;
        assert!(
            error <= options.tolerance * options.global_tolerance_margin,
            "mode={mode}, max absolute residual={error:e}"
        );
    }
    Ok(())
}
