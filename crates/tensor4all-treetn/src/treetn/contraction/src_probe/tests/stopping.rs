//! When one edge of adaptive SRC stops (#1968).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike};
use tensor4all_tensorbackend::{
    default_cpu_execution_context, explicit::Session, CpuBackend, CpuEngine, CpuExecutionContext,
    ExecutionContext,
};

use super::super::{factorize_probe_batches_using, ContextSrcOps, SrcOps};
use crate::treetn::contraction::SessionViewLeaves;
use crate::treetn::contraction::{
    src_sum::{Cancellation, SumNorms},
    SrcOptions,
};

/// Bond dimension and number of probed columns for the sketch columns
/// `column(k)`, which must be the same on the host and in a session.
fn grow(
    options: &SrcOptions,
    maximum: usize,
    column: impl Fn(usize) -> Vec<f64>,
) -> (usize, usize) {
    let run = |ops: &dyn SrcOps<IdxTensor>| {
        let row = DynIndex::new_dyn(column(0).len());
        let mut probed = 0;
        let (basis, bond) = factorize_probe_batches_using::<IdxTensor, _>(
            std::slice::from_ref(&row),
            options.min_rank,
            maximum,
            options,
            "test",
            |start, width| {
                assert_eq!(start, probed);
                probed += width;
                let batch = DynIndex::new_dyn(width);
                let values: Vec<f64> = (start..probed).flat_map(&column).collect();
                let tensor = IdxTensor::from_dense(vec![row.clone(), batch.clone()], values)?;
                Ok((tensor, batch, SumNorms::default()))
            },
            &mut Cancellation::new(1),
            ops,
        )
        .unwrap();
        assert_eq!(basis.indices(), [row.clone(), bond.clone()]);
        (bond.dim(), probed)
    };
    let global = ExecutionContext::Cpu(default_cpu_execution_context());
    let expected = run(&ContextSrcOps(&global));
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    assert_eq!(run(&SessionViewLeaves::new(&mut session)), expected);
    expected
}

/// Column `k` of a random matrix with `rows` rows and the given rank.
fn low_rank(rows: usize, rank: usize) -> impl Fn(usize) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let basis: Vec<f64> = (0..rows * rank)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    move |column| {
        let mut rng = ChaCha8Rng::seed_from_u64(column as u64);
        let mut values = vec![0.0; rows];
        for basis in basis.chunks_exact(rows) {
            let weight = rng.random_range(-1.0..1.0);
            for (value, basis) in values.iter_mut().zip(basis) {
                *value += weight * basis;
            }
        }
        values
    }
}

#[test]
fn a_dropped_column_does_not_stop_the_growth() {
    // Column 2 repeats column 0, which used to stop the edge at rank 2.
    let independent = low_rank(40, 6);
    let column = |k: usize| {
        independent(if k < 2 {
            k
        } else if k == 2 {
            0
        } else {
            (k - 1) % 6
        })
    };
    let options = SrcOptions::adaptive(1e-8, 40).with_rank_increment(1);
    let (bond, probed) = grow(&options, 40, column);
    assert_eq!(bond, 6);
    assert!(probed <= 10, "{probed}");
}

#[test]
fn a_low_rank_range_stops_early_without_extra_bonds() {
    for rank in [2, 5, 8] {
        for rtol in [1e-3, 1e-10, 0.0] {
            for increment in [1, 3, 8] {
                let options = SrcOptions::adaptive(rtol, 60).with_rank_increment(increment);
                let (bond, probed) = grow(&options, 60, low_rank(60, rank));
                assert_eq!(bond, rank, "rtol {rtol:e}, increment {increment}");
                // One incomplete batch and at most two without a new direction.
                assert!(probed <= rank + 3 * increment, "{probed}");
            }
        }
    }
}

#[test]
fn growth_stops_when_the_row_space_is_used_up() {
    let options = SrcOptions::adaptive(0.0, 60);
    let full = low_rank(7, 7);
    assert_eq!(grow(&options, 7, &full), (7, 7));
    // Also with repeated columns.
    assert_eq!(grow(&options, 7, |k| full(k - k / 3)), (5, 7));
}

#[test]
fn growth_stops_at_the_rank_cap() {
    let options = SrcOptions::adaptive(0.0, 10);
    let full = low_rank(40, 40);
    assert_eq!(grow(&options, 10, |k| full(k - k / 3)), (7, 10));
    assert_eq!(grow(&options, 10, &full), (10, 10));
}

#[test]
fn an_explicit_context_estimates_with_dropped_columns() {
    let context = ExecutionContext::Cpu(std::sync::Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::new(),
    )));
    let ops: &dyn SrcOps<IdxTensor> = &ContextSrcOps(&context);
    let (row, batch) = (DynIndex::new_dyn(8), DynIndex::new_dyn(5));
    let values = (0..5).flat_map(low_rank(8, 3)).collect();
    let tensor = ops.dense(vec![row.clone(), batch.clone()], values).unwrap();
    let mut growth = ops.factorize_batch(None, &tensor, &batch, &[row]).unwrap();
    assert_eq!(growth.rank, 3);
    let estimate = ops.estimate(&mut growth).unwrap();
    assert!(estimate.error < 1e-10 * estimate.norm);
}
