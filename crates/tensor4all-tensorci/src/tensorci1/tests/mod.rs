use super::*;
use num_complex::Complex64;
use tensor4all_simplett::AbstractTensorTrain;
use tensor4all_tensorbackend::from_vec2d;

#[test]
fn test_matrix_ci_reconstructs_rank1_outer_product() {
    let pivot_cols = from_vec2d(vec![vec![14.0_f64], vec![21.0], vec![35.0]]);
    let pivot_rows = from_vec2d(vec![vec![14.0_f64, 22.0]]);
    let ci = matrix_ci::MatrixCI::new(vec![0], vec![0], pivot_cols, pivot_rows).unwrap();

    assert_eq!(ci.rank(), 1);
    assert_eq!(ci.row_indices(), &[0]);
    assert_eq!(ci.col_indices(), &[0]);
    assert!((ci.evaluate(0, 0).unwrap() - 14.0).abs() < 1e-12);
    assert!((ci.evaluate(2, 1).unwrap() - 55.0).abs() < 1e-12);
}

#[test]
fn test_matrix_ci_evaluate_uses_pivot_block_solve() {
    let pivot_cols = from_vec2d(vec![vec![1.0_f64, 2.0], vec![3.0, 5.0]]);
    let pivot_rows = from_vec2d(vec![vec![1.0_f64, 2.0], vec![3.0, 5.0]]);
    let ci = matrix_ci::MatrixCI::new(vec![0, 1], vec![0, 1], pivot_cols, pivot_rows).unwrap();

    assert!((ci.evaluate(0, 0).unwrap() - 1.0).abs() < 1e-12);
    assert!((ci.evaluate(0, 1).unwrap() - 2.0).abs() < 1e-12);
    assert!((ci.evaluate(1, 0).unwrap() - 3.0).abs() < 1e-12);
    assert!((ci.evaluate(1, 1).unwrap() - 5.0).abs() < 1e-12);
}

#[test]
fn test_matrix_ci_rejects_factor_rank_mismatch() {
    let left = from_vec2d(vec![vec![1.0_f64, 2.0]]);
    let right = from_vec2d(vec![vec![3.0_f64]]);
    let err = matrix_ci::MatrixCI::new(vec![0], vec![0], left, right).unwrap_err();

    assert!(matches!(err, TCIError::DimensionMismatch { .. }));
    assert!(err.to_string().contains("rank mismatch"));
}

#[test]
fn test_matrix_ci_evaluate_rejects_left_right_rank_mismatch() {
    let left = from_vec2d(vec![vec![1.0_f64, 2.0]]);
    let right = from_vec2d(vec![vec![3.0_f64, 4.0]]);
    let ci = matrix_ci::MatrixCI::new(vec![0], vec![0, 1], left, right).unwrap();
    let err = ci.evaluate(0, 0).unwrap_err();

    assert!(matches!(err, TCIError::DimensionMismatch { .. }));
    assert!(err
        .to_string()
        .contains("requires matching left/right ranks"));
}

#[test]
fn test_crossinterpolate1_rank2_function() {
    let f = |idx: &MultiIndex| (idx[0] + idx[1] + 1) as f64;
    let (tci, ranks, errors) = crossinterpolate1::<f64, _>(
        f,
        vec![4, 4],
        vec![3, 3],
        TCI1Options {
            tolerance: 1e-12,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert!(!ranks.is_empty());
    assert!(!errors.is_empty());
    assert!((tci.evaluate(&[2, 3]).unwrap() - 6.0).abs() < 1e-10);
    let tt = tci.to_tensor_train().unwrap();
    assert!((tt.evaluate(&[2, 3]).unwrap() - 6.0).abs() < 1e-10);
}

#[test]
fn test_crossinterpolate1_three_site_product() {
    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 2) * (idx[2] + 3)) as f64;
    let (tci, ranks, errors) = crossinterpolate1::<f64, _>(
        f,
        vec![3, 3, 3],
        vec![2, 2, 2],
        TCI1Options {
            tolerance: 1e-12,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert!(!ranks.is_empty());
    assert!(!errors.is_empty());
    let tt = tci.to_tensor_train().unwrap();
    assert!((tt.evaluate(&[1, 2, 0]).unwrap() - 24.0).abs() < 1e-10);
}

#[test]
fn test_tensorci1_lorentz_local_pivot_sweep_grows_rank() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };
    let mut tci = TensorCI1::from_function(&f, local_dims, vec![0; 5]).unwrap();

    assert_eq!(tci.link_dims(), vec![1, 1, 1, 1]);
    assert_eq!(tci.rank(), 1);

    for bond in 0..4 {
        tci.add_pivot(bond, &f, 1e-8).unwrap();
    }

    assert_eq!(tci.link_dims(), vec![2, 2, 2, 2]);
    assert_eq!(tci.rank(), 2);
}

#[test]
fn test_tensorci1_global_pivot_is_inserted_and_deduplicated() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };
    let mut tci = TensorCI1::from_function(&f, local_dims, vec![0; 5]).unwrap();
    for bond in 0..4 {
        tci.add_pivot(bond, &f, 1e-8).unwrap();
    }

    let global_pivot = vec![1, 8, 9, 4, 6];
    tci.add_global_pivot(&f, global_pivot.clone(), 1e-12)
        .unwrap();

    assert_eq!(tci.link_dims(), vec![3, 3, 3, 3]);
    assert_eq!(tci.rank(), 3);
    assert!((tci.evaluate(&global_pivot).unwrap() - f(&global_pivot)).abs() < 1e-10);

    tci.add_global_pivot(&f, global_pivot.clone(), 1e-12)
        .unwrap();
    assert_eq!(tci.link_dims(), vec![3, 3, 3, 3]);
    assert_eq!(tci.rank(), 3);
    assert!((tci.evaluate(&global_pivot).unwrap() - f(&global_pivot)).abs() < 1e-10);
}

#[test]
fn test_add_global_pivot_at_zero_tolerance_noops_when_already_interpolated() {
    let f = asymmetric_global_pivot_target;
    let mut tci = TensorCI1::from_function(&f, vec![3, 3, 3], vec![0, 0, 0]).unwrap();
    tci.add_global_pivot(&f, vec![0, 1, 1], 0.0).unwrap();
    let ranks = tci.link_dims();
    // A pivot the train already interpolates exactly is a no-op at abstol=0,
    // even when the bond is at its true full rank (issue #1346).
    tci.add_global_pivot(&f, vec![1, 1, 1], 0.0).unwrap();
    assert_eq!(tci.link_dims(), ranks);
}

#[test]
fn test_add_global_pivot_inserts_at_positive_tolerance_boundary() {
    let f = asymmetric_global_pivot_target;
    let pivot = vec![0, 1, 1];
    let mut tci = TensorCI1::from_function(&f, vec![3, 3, 3], vec![0, 0, 0]).unwrap();
    assert_eq!(f(&pivot) - tci.evaluate(&pivot).unwrap(), 1.0);

    tci.add_global_pivot(&f, pivot.clone(), 1.0).unwrap();
    assert_eq!(tci.link_dims(), vec![2, 2]);
    assert!((tci.evaluate(&pivot).unwrap() - f(&pivot)).abs() < 1e-12);
}

#[test]
fn test_crossinterpolate1_forward_sweep_matches_manual_local_pivots() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };

    let mut manual = TensorCI1::from_function(&f, local_dims.clone(), vec![0; 5]).unwrap();
    for expected_rank in 2..=8 {
        for bond in 0..manual.len() - 1 {
            manual.add_pivot(bond, &f, 1e-8).unwrap();
        }
        assert_eq!(manual.link_dims(), vec![expected_rank; manual.len() - 1]);
    }

    let (automatic, ranks, _errors) = crossinterpolate1::<f64, _>(
        f,
        local_dims,
        vec![0; 5],
        TCI1Options {
            tolerance: 0.0,
            max_iter: 8,
            pivot_tolerance: 1e-8,
            sweep_strategy: TCI1SweepStrategy::Forward,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert_eq!(automatic.link_dims(), manual.link_dims());
    assert_eq!(ranks, (2..=8).collect::<Vec<_>>());
}

#[test]
fn test_crossinterpolate1_backward_sweep_matches_manual_local_pivots() {
    let local_dims = vec![6; 4];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };

    let mut manual = TensorCI1::from_function(&f, local_dims.clone(), vec![0; 4]).unwrap();
    for expected_rank in 2..=5 {
        for bond in (0..manual.len() - 1).rev() {
            manual.add_pivot(bond, &f, 1e-8).unwrap();
        }
        assert_eq!(manual.link_dims(), vec![expected_rank; manual.len() - 1]);
    }

    let (automatic, ranks, _errors) = crossinterpolate1::<f64, _>(
        f,
        local_dims,
        vec![0; 4],
        TCI1Options {
            tolerance: 0.0,
            max_iter: 5,
            pivot_tolerance: 1e-8,
            sweep_strategy: TCI1SweepStrategy::Backward,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert_eq!(automatic.link_dims(), manual.link_dims());
    assert_eq!(ranks, (2..=5).collect::<Vec<_>>());
}

#[test]
fn test_crossinterpolate1_lorentz_converges_and_matches_tensor_train() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };
    let (tci, ranks, errors) = crossinterpolate1::<f64, _>(
        f,
        local_dims,
        vec![0; 5],
        TCI1Options {
            tolerance: 1e-12,
            max_iter: 200,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    let tt = tci.to_tensor_train().unwrap();

    assert!(tci.pivot_errors().iter().all(|&err| err <= 1e-12));
    assert!(tci.link_dims().iter().all(|&dim| dim <= 200));
    assert!(tci.rank() <= 200);
    assert_eq!(ranks.last().copied(), Some(tci.rank()));
    assert!(!errors.is_empty());
    assert!(errors.last().copied().unwrap().is_finite());

    for i0 in 0..3 {
        for i1 in 0..3 {
            for i2 in 0..3 {
                for i3 in 0..3 {
                    for i4 in 0..3 {
                        let idx = vec![i0, i1, i2, i3, i4];
                        let expected = f(&idx);
                        assert!((tci.evaluate(&idx).unwrap() - expected).abs() < 1e-9);
                        assert!((tt.evaluate(&idx).unwrap() - expected).abs() < 1e-9);
                    }
                }
            }
        }
    }
}

#[test]
fn test_crossinterpolate1_complex_lorentz_converges() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        Complex64::new(0.0, 1.0 / denom)
    };
    let (tci, _ranks, errors) = crossinterpolate1::<Complex64, _>(
        f,
        local_dims,
        vec![0; 5],
        TCI1Options {
            tolerance: 1e-12,
            max_iter: 200,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert!(tci.pivot_errors().iter().all(|&err| err <= 1e-12));
    assert!(!errors.is_empty());
    assert!(errors.last().copied().unwrap().is_finite());
    let idx = vec![2, 1, 0, 2, 1];
    assert!((tci.evaluate(&idx).unwrap() - f(&idx)).norm() < 1e-9);
}

#[test]
fn test_crossinterpolate1_additional_pivots_converges_with_duplicates() {
    let local_dims = vec![10; 5];
    let f = |idx: &MultiIndex| {
        let denom = idx
            .iter()
            .map(|&i| {
                let x = (i + 1) as f64;
                x * x
            })
            .sum::<f64>()
            + 1.0;
        1.0 / denom
    };
    let (tci, ranks, errors) = crossinterpolate1::<f64, _>(
        f,
        local_dims,
        vec![0; 5],
        TCI1Options {
            tolerance: 1e-12,
            max_iter: 200,
            additional_pivots: vec![
                vec![9, 7, 9, 3, 3],
                vec![4, 3, 7, 8, 2],
                vec![6, 6, 9, 4, 8],
                vec![6, 6, 9, 4, 8],
            ],
            ..TCI1Options::default()
        },
    )
    .unwrap();

    assert!(tci.pivot_errors().iter().all(|&err| err <= 1e-12));
    assert!(tci.link_dims().iter().all(|&dim| dim <= 200));
    assert!(tci.rank() <= 200);
    assert_eq!(ranks.last().copied(), Some(tci.rank()));
    assert!(!errors.is_empty());
    assert!((tci.evaluate(&[2, 1, 0, 2, 1]).unwrap() - f(&vec![2, 1, 0, 2, 1])).abs() < 1e-9);
}

#[test]
fn test_crossinterpolate1_rejects_invalid_options_before_callback() {
    use std::cell::Cell;

    for tolerance in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let calls = Cell::new(0);
        let options = TCI1Options {
            tolerance,
            ..TCI1Options::default()
        };
        let error = crossinterpolate1::<f64, _>(
            |_| {
                calls.set(calls.get() + 1);
                1.0
            },
            vec![2, 2],
            vec![0, 0],
            options,
        )
        .unwrap_err();
        assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
        assert_eq!(calls.get(), 0);
    }

    for pivot_tolerance in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let options = TCI1Options {
            pivot_tolerance,
            ..TCI1Options::default()
        };
        let error =
            crossinterpolate1::<f64, _>(|_| 1.0, vec![2, 2], vec![0, 0], options).unwrap_err();
        assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    }

    let error = crossinterpolate1::<f64, _>(
        |_| 1.0,
        vec![2, 2],
        vec![0, 0],
        TCI1Options {
            max_iter: 0,
            ..TCI1Options::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
}

#[test]
fn test_tensorci1_raw_tolerances_validate_before_callback_and_accept_zero() {
    use std::cell::Cell;

    let calls = Cell::new(0);
    let f = |idx: &MultiIndex| {
        calls.set(calls.get() + 1);
        (idx[0] + idx[1] + 1) as f64
    };
    let mut tci = TensorCI1::<f64>::from_function(&f, vec![2, 2], vec![0, 0]).unwrap();

    calls.set(0);
    let error = tci.add_pivot(0, &f, f64::NAN).unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);

    calls.set(0);
    let error = tci.add_global_pivot(&f, vec![1, 1], -1.0).unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);

    tci.add_pivot(0, &f, 0.0).unwrap();
    tci.add_global_pivot(&f, vec![1, 1], 0.0).unwrap();
}

#[test]
fn test_crossinterpolate1_rejects_invalid_first_pivots() {
    let f = |idx: &MultiIndex| (idx[0] + idx[1] + 1) as f64;

    let err =
        crossinterpolate1::<f64, _>(f, vec![2, 2], vec![0], TCI1Options::default()).unwrap_err();
    assert!(matches!(err, TCIError::DimensionMismatch { .. }));

    let err =
        crossinterpolate1::<f64, _>(f, vec![2, 2], vec![0, 2], TCI1Options::default()).unwrap_err();
    assert!(matches!(err, TCIError::IndexOutOfBounds { .. }));

    let zero = |_idx: &MultiIndex| 0.0_f64;
    let err = crossinterpolate1::<f64, _>(zero, vec![2, 2], vec![0, 0], TCI1Options::default())
        .unwrap_err();
    assert!(matches!(err, TCIError::InvalidPivot { .. }));
}

/// Uncached reference: rebuilds the normalized tensor train directly from the
/// state's site tensors, bypassing the evaluation cache.
fn uncached_tensor_train(tci: &TensorCI1<f64>) -> SimpleTensorTrain<f64> {
    let tensors = (0..tci.len())
        .map(|site| tci.normalized_site_tensor(site).unwrap())
        .collect();
    SimpleTensorTrain::new(tensors).unwrap()
}

/// Issue #787: repeated pointwise evaluation must reuse one normalized
/// tensor train instead of rebuilding it (and its per-site linear solves) per
/// call.
#[test]
fn test_evaluate_reuses_one_normalized_tensor_train() {
    reset_normalized_tensor_train_builds();
    let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
    let (tci, _ranks, _errors) =
        crossinterpolate1::<f64, _>(f, vec![4, 4], vec![3, 3], TCI1Options::default()).unwrap();
    assert_eq!(
        normalized_tensor_train_builds(),
        0,
        "interpolation itself must not build the normalized tensor train"
    );

    let reference = uncached_tensor_train(&tci);
    for point in [[0, 0], [1, 2], [2, 3], [3, 1], [0, 3]] {
        let value = tci.evaluate(&point).unwrap();
        assert!((value - reference.evaluate(&point).unwrap()).abs() < 1e-12);
    }
    assert_eq!(
        normalized_tensor_train_builds(),
        1,
        "repeated evaluation must build the normalized tensor train once"
    );

    // The explicit conversion reuses the same cached train.
    let converted = tci.to_tensor_train().unwrap();
    assert_eq!(normalized_tensor_train_builds(), 1);
    assert!(
        (converted.evaluate(&[1, 2]).unwrap() - reference.evaluate(&[1, 2]).unwrap()).abs() < 1e-12
    );
}

/// Issue #787: an unoptimized state must keep reporting the documented error
/// instead of failing inside the cache fill.
#[test]
fn test_evaluate_on_unavailable_state_reports_invalid_operation() {
    let tci = TensorCI1::<f64>::new(vec![2, 3]).unwrap();
    assert!(matches!(
        tci.evaluate(&[0, 0]).unwrap_err(),
        TCIError::InvalidOperation { .. }
    ));
    assert!(tci.to_tensor_train().is_err());
}

/// Issue #787: both pivot mutations must invalidate the cached train, so the
/// next evaluation reflects the updated interpolation.
#[test]
fn test_pivot_mutations_invalidate_the_cached_tensor_train() {
    let f = |idx: &Vec<usize>| {
        if idx[0] == 2 && idx[1] == 3 {
            7.0
        } else {
            (idx[0] + idx[1] + 1) as f64
        }
    };

    // add_global_pivot: the probe point is inaccurate before the insertion.
    let (mut tci, _ranks, _errors) = crossinterpolate1::<f64, _>(
        &f,
        vec![4, 4],
        vec![0, 0],
        TCI1Options {
            max_iter: 1,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    reset_normalized_tensor_train_builds();
    let before = tci.evaluate(&[2, 3]).unwrap();
    assert!(
        (before - 7.0).abs() > 1e-6,
        "probe point must be inaccurate before the pivot is added, got {before}"
    );
    assert_eq!(normalized_tensor_train_builds(), 1);

    tci.add_global_pivot(&f, vec![2, 3], 0.0).unwrap();
    assert_eq!(normalized_tensor_train_builds(), 2);
    let reference = uncached_tensor_train(&tci);
    let after = tci.evaluate(&[2, 3]).unwrap();
    assert!(
        (after - 7.0).abs() < 1e-10,
        "evaluation after add_global_pivot used a stale cached train: {after}"
    );
    assert!(
        (after - reference.evaluate(&[2, 3]).unwrap()).abs() < 1e-12,
        "cached evaluation must agree with an uncached reconstruction"
    );
    assert_eq!(
        normalized_tensor_train_builds(),
        2,
        "evaluation must reuse the train validated by global pivot insertion"
    );

    // add_pivot: a fresh state whose local sweep genuinely inserts a pivot.
    let g = |idx: &Vec<usize>| (idx[0] * idx[1] + 1) as f64;
    let (mut tci, _ranks, _errors) = crossinterpolate1::<f64, _>(
        g,
        vec![4, 4],
        vec![0, 0],
        TCI1Options {
            max_iter: 1,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    reset_normalized_tensor_train_builds();
    let _ = tci.evaluate(&[3, 3]).unwrap();
    assert_eq!(normalized_tensor_train_builds(), 1);

    tci.add_pivot(0, &g, 0.0).unwrap();
    let reference = uncached_tensor_train(&tci);
    let value = tci.evaluate(&[3, 3]).unwrap();
    assert!(
        (value - reference.evaluate(&[3, 3]).unwrap()).abs() < 1e-12,
        "cached evaluation after add_pivot must agree with an uncached reconstruction"
    );
    assert_eq!(
        normalized_tensor_train_builds(),
        2,
        "add_pivot must rebuild exactly once"
    );
}

/// Issue #787: pivot requests that change nothing must keep the cached train.
#[test]
fn test_noop_pivot_updates_keep_the_cached_tensor_train() {
    let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
    let (mut tci, _ranks, _errors) =
        crossinterpolate1::<f64, _>(&f, vec![4, 4], vec![3, 3], TCI1Options::default()).unwrap();
    reset_normalized_tensor_train_builds();
    let _ = tci.evaluate(&[2, 3]).unwrap();
    assert_eq!(normalized_tensor_train_builds(), 1);

    // The point is already interpolated exactly, so the early return keeps the cache.
    tci.add_global_pivot(&f, vec![2, 3], 1e9).unwrap();
    let _ = tci.evaluate(&[2, 3]).unwrap();
    assert_eq!(
        normalized_tensor_train_builds(),
        1,
        "a rejected pivot must not invalidate the cached train"
    );

    // A duplicate pivot changes no state, so the cache must stay valid across
    // the whole request and the following evaluation.
    let builds_before_duplicate = normalized_tensor_train_builds();
    tci.add_global_pivot(&f, vec![3, 3], 0.0).unwrap();
    assert_eq!(
        normalized_tensor_train_builds(),
        builds_before_duplicate,
        "a duplicate pivot must not invalidate the cached train"
    );
    let _ = tci.evaluate(&[2, 3]).unwrap();
    assert_eq!(
        normalized_tensor_train_builds(),
        builds_before_duplicate,
        "evaluation after a duplicate pivot must reuse the cached train"
    );
}

/// Issue #787: clones must not share evaluation state.
#[test]
fn test_clones_have_independent_evaluation_caches() {
    // Underfit on purpose: the clone's pivot insertion must change its own
    // approximation, which a converged state could not show.
    let f = |idx: &Vec<usize>| (idx[0] * idx[1] + 1) as f64;
    let (tci, _ranks, _errors) = crossinterpolate1::<f64, _>(
        &f,
        vec![4, 4],
        vec![0, 0],
        TCI1Options {
            max_iter: 1,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    let probe = vec![3, 3];
    let original_value = tci.evaluate(&probe).unwrap();

    let mut clone = tci.clone();
    assert_eq!(clone.evaluate(&probe).unwrap(), original_value);
    clone.add_pivot(0, &f, 0.0).unwrap();
    let clone_value = clone.evaluate(&probe).unwrap();
    assert!(
        (clone_value - original_value).abs() > 1e-9,
        "the clone's pivot insertion must change its approximation: {clone_value} vs {original_value}"
    );

    // The original keeps its own values and its own cache: evaluating it again
    // needs no rebuild, so the clone's mutation did not invalidate it.
    reset_normalized_tensor_train_builds();
    assert_eq!(tci.evaluate(&probe).unwrap(), original_value);
    assert_eq!(
        normalized_tensor_train_builds(),
        0,
        "the original must keep its own cached train across a clone mutation"
    );
    assert_eq!(tci.evaluate(&probe).unwrap(), original_value);
    assert_eq!(normalized_tensor_train_builds(), 0);
}

/// Issue #787: index errors are unchanged by the cache, before and after the
/// first build, and must not disturb the cache.
#[test]
fn test_invalid_index_errors_before_and_after_the_cache_is_built() {
    let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
    let (tci, _ranks, _errors) =
        crossinterpolate1::<f64, _>(&f, vec![4, 4], vec![3, 3], TCI1Options::default()).unwrap();

    assert!(matches!(
        tci.evaluate(&[1]).unwrap_err(),
        TCIError::SimpleTensorTrain(_)
    ));
    assert!((tci.evaluate(&[2, 3]).unwrap() - 6.0).abs() < 1e-10);
    assert!(matches!(
        tci.evaluate(&[9, 9]).unwrap_err(),
        TCIError::SimpleTensorTrain(_)
    ));
    assert!((tci.evaluate(&[2, 3]).unwrap() - 6.0).abs() < 1e-10);
}

#[test]
fn test_crossinterpolate1_unequal_dims_matches_function_on_full_grid() {
    let dims = vec![2usize, 3, 4];
    let f = |idx: &MultiIndex| {
        let (a, b, c) = (idx[0] as f64, idx[1] as f64, idx[2] as f64);
        (1.0 + a) * (2.0 + b) + 0.5 * (1.0 + b) * (3.0 + c) * (a + 1.0)
    };
    let (tci, _, _) = crossinterpolate1::<f64, _>(
        f,
        dims.clone(),
        vec![1, 2, 3],
        TCI1Options {
            tolerance: 1e-12,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    let tt = tci.to_tensor_train().unwrap();

    let mut max_err = 0.0f64;
    for a in 0..dims[0] {
        for b in 0..dims[1] {
            for c in 0..dims[2] {
                let index = vec![a, b, c];
                max_err = max_err.max((tt.evaluate(&index).unwrap() - f(&index)).abs());
            }
        }
    }
    assert!(max_err < 1e-9, "max abs error {max_err}");
}

#[test]
fn test_pi_sets_enumerate_the_column_major_fused_grid() {
    let (tci, _, _) = crossinterpolate1::<f64, _>(
        |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 2) + idx[2] * idx[0]) as f64,
        vec![2, 3, 4],
        vec![1, 2, 3],
        TCI1Options {
            tolerance: 1e-12,
            ..TCI1Options::default()
        },
    )
    .unwrap();

    for site in 0..tci.len() {
        let site_dim = tci.local_dims[site];
        let left_dim = tci.i_set[site].len();
        let pi_i_set = tci.build_pi_i_set(site).unwrap();
        assert_eq!(pi_i_set.len(), left_dim * site_dim);
        for position in 0..pi_i_set.len() {
            // `position = left + left_dim * site`
            let mut expected = tci.i_set[site][position % left_dim].clone();
            expected.push(position / left_dim);
            assert_eq!(pi_i_set[position], expected);
        }

        let right_dim = tci.j_set[site].len();
        let pi_j_set = tci.build_pi_j_set(site).unwrap();
        assert_eq!(pi_j_set.len(), site_dim * right_dim);
        for position in 0..pi_j_set.len() {
            // `position = site + site_dim * right`
            let mut expected = vec![position % site_dim];
            expected.extend(tci.j_set[site][position / site_dim].iter().copied());
            assert_eq!(pi_j_set[position], expected);
        }
    }
}

#[test]
fn test_tensor_from_left_matrix_inverts_as_left_matrix() {
    let data: Vec<f64> = (0..24).map(|x| x as f64).collect();
    let tensor = tensor4all_simplett::tensor3_from_data(data, 2, 3, 4).unwrap();
    let (flat, rows, cols) = tensor.as_left_matrix();
    let matrix = Matrix::from_col_major_vec(rows, cols, flat);

    let rebuilt = tensor_from_left_matrix(2, 3, 4, &matrix).unwrap();
    assert_eq!(rebuilt, tensor);
}

#[test]
fn test_update_site_tensor_from_matrix_decodes_left_and_right_fusions() {
    let data: Vec<f64> = (0..24).map(|x| x as f64).collect();
    let expected = tensor4all_simplett::tensor3_from_data(data, 2, 3, 4).unwrap();

    let mut tci = TensorCI1::<f64>::new(vec![3, 3, 3]).unwrap();
    tci.i_set[1] = IndexSet::from_vec(vec![vec![0], vec![1]]);
    tci.j_set[1] = IndexSet::from_vec(vec![vec![0], vec![1], vec![2], vec![3]]);

    let (flat, rows, cols) = expected.as_left_matrix();
    tci.update_site_tensor_from_matrix(1, &Matrix::from_col_major_vec(rows, cols, flat))
        .unwrap();
    assert_eq!(tci.t_tensors[1], expected);

    let (flat, rows, cols) = expected.as_right_matrix();
    tci.update_site_tensor_from_matrix(1, &Matrix::from_col_major_vec(rows, cols, flat))
        .unwrap();
    assert_eq!(tci.t_tensors[1], expected);
}

fn asymmetric_global_pivot_target(idx: &MultiIndex) -> f64 {
    1.0 + (idx[1] as f64) * ((idx[0] + idx[2] + 1) as f64)
}

#[test]
fn test_add_global_pivot_pairs_asymmetric_bonds() {
    let f = asymmetric_global_pivot_target;
    for (pivot, expects_row) in [(vec![0, 1, 1], true), (vec![1, 1, 0], false)] {
        let mut tci = TensorCI1::from_function(&f, vec![3, 3, 3], vec![0, 0, 0]).unwrap();
        assert_eq!(tci.evaluate(&pivot).unwrap(), 2.0);

        tci.add_global_pivot(&f, pivot.clone(), 0.0).unwrap();
        let filler_set = if expects_row {
            tci.i_set(1)
        } else {
            tci.j_set(1)
        };
        assert_eq!(filler_set, &[vec![0], vec![2]]);
        for bond in 0..2 {
            assert!(tci.i_set(bond + 1).contains(&pivot[..=bond].to_vec()));
            assert!(tci.j_set(bond).contains(&pivot[bond + 1..].to_vec()));
        }
        let tt = tci.to_tensor_train().unwrap();
        assert_eq!(tt.link_dims(), vec![2, 2]);
        assert!((tt.evaluate(&pivot).unwrap() - 3.0).abs() < 1e-12);
        assert!((tci.evaluate(&pivot).unwrap() - 3.0).abs() < 1e-12);
        for bond in 0..2 {
            tci.add_pivot(bond, &f, 1e-12).unwrap();
        }
        assert!((tci.evaluate(&pivot).unwrap() - 3.0).abs() < 1e-12);
    }
}

#[test]
fn test_crossinterpolate1_inserts_asymmetric_additional_pivot_before_sweeping() {
    let pivot = vec![0, 1, 1];
    let (tci, ranks, _) = crossinterpolate1(
        asymmetric_global_pivot_target,
        vec![3, 3, 3],
        vec![0, 0, 0],
        TCI1Options {
            additional_pivots: vec![pivot.clone()],
            max_iter: 2,
            ..TCI1Options::default()
        },
    )
    .unwrap();
    assert!(ranks.is_empty());
    assert_eq!(tci.link_dims(), vec![2, 2]);
    assert!(tci.j_set(0).contains(&vec![1, 1]));
    assert!((tci.evaluate(&pivot).unwrap() - 3.0).abs() < 1e-12);
}

#[test]
fn test_add_global_pivot_chooses_a_usable_partner_at_mixed_scales() {
    let scale = (1_u64 << 50) as f64;
    for delta in [0.5, 2.0] {
        let f = |idx: &MultiIndex| {
            if idx[1..] == [1, 1] {
                [2.0, 2.0 * scale + delta, 0.25][idx[0]]
            } else {
                [1.0, scale, 0.0][idx[0]]
            }
        };
        let mut tci = TensorCI1::from_function(&f, vec![3, 3, 3], vec![0, 0, 0]).unwrap();
        tci.add_global_pivot(&f, vec![0, 1, 1], 0.0).unwrap();
        assert_eq!(tci.i_set(1), &[vec![0], vec![2]], "delta = {delta}");
        assert!((tci.evaluate(&[0, 1, 1]).unwrap() - 2.0).abs() < 1e-12);
    }
}

#[test]
fn test_add_global_pivot_accepts_independent_partner_at_different_scale() {
    let scale = (1_u64 << 60) as f64;
    let small_entry = [1, 1, 1];
    for pivot in [vec![0, 1, 1], vec![1, 1, 0]] {
        let f = |idx: &MultiIndex| {
            if idx == &[0, 0, 0] || idx == &pivot {
                scale
            } else if idx == &small_entry {
                1.0
            } else {
                0.0
            }
        };
        let mut tci = TensorCI1::from_function(&f, vec![2, 2, 2], vec![0, 0, 0]).unwrap();

        // The sole filler makes a triangular cross with scales 2^60 and 1.
        tci.add_global_pivot(&f, pivot.clone(), 0.0).unwrap();
        assert_eq!(tci.link_dims(), vec![2, 2]);
        assert_eq!(tci.evaluate(&pivot).unwrap(), scale);
        assert_eq!(tci.evaluate(&small_entry).unwrap(), 1.0);
    }
}

fn assert_unusable_global_pivot_preserves_train<T>(
    mut tci: TensorCI1<T>,
    f: &impl Fn(&MultiIndex) -> T,
) -> TCIError
where
    T: Scalar + TTScalar + MatrixLuciScalar + MatrixSolveScalar,
{
    let pivot = vec![0, 1, 1];
    let before = tci.evaluate(&pivot).unwrap();
    let error = tci.add_global_pivot(f, pivot.clone(), 0.0).unwrap_err();
    assert_eq!(tci.to_tensor_train().unwrap().link_dims(), vec![1, 1]);
    assert_eq!(tci.i_set(2), &[vec![0, 0]]);
    assert_eq!(tci.j_set(0), &[vec![0, 0]]);
    assert_eq!(Scalar::abs_val(tci.evaluate(&pivot).unwrap() - before), 0.0);
    error
}

fn assert_scaled_singular_pivot_preserves_train<T>(first_dim: usize, offset: f64, interaction: f64)
where
    T: Scalar + TTScalar + MatrixLuciScalar + MatrixSolveScalar,
{
    let f = |idx: &MultiIndex| T::from_f64(offset + interaction * (idx[1] * idx[2]) as f64);
    let tci = TensorCI1::from_function(&f, vec![first_dim, 3, 3], vec![0, 0, 0]).unwrap();
    assert_unusable_global_pivot_preserves_train(tci, &f);
}

#[test]
fn test_add_global_pivot_rejects_dependent_partner_above_aca_roundoff_cutoff() {
    let f = |idx: &MultiIndex| {
        if idx[1..] == [1, 1] {
            [97.0_f64, 485.0][idx[0]]
        } else {
            [117.0, 585.0][idx[0]]
        }
    };
    // The proposed row is exactly five times the retained row.
    let tci = TensorCI1::from_function(&f, vec![2, 2, 2], vec![0, 0, 0]).unwrap();
    let error = assert_unusable_global_pivot_preserves_train(tci, &f);
    assert!(matches!(error, TCIError::InvalidPivot { message }
        if message.contains("bond 0 has no usable partner")));
}

#[test]
fn test_add_global_pivot_rolls_back_when_full_rank_candidates_cannot_pair_fixed_column() {
    let f = |idx: &MultiIndex| {
        let row = if idx[1..] == [1, 1] { 0 } else { idx[1] };
        f64::from(idx[0] == row)
    };
    let tci = TensorCI1::from_function(&f, vec![3, 3, 3], vec![0, 0, 0]).unwrap();
    // The original identity columns stay in the candidate matrix after
    // extending its suffixes, so it has full row rank. The requested column
    // duplicates the retained one, so no row can complete this particular pair.
    assert_eq!(
        tci.pi[0].as_col_major_slice(),
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
    let error = assert_unusable_global_pivot_preserves_train(tci, &f);
    assert!(matches!(error, TCIError::InvalidPivot { message }
        if message.contains("bond 0 has no usable partner")));
}

#[test]
fn test_add_global_pivot_leaves_train_usable_without_a_viable_pair() {
    // In the scaled cases, rounding can give identical rows an ACA pivot
    // residual larger than machine epsilon.
    for (first_dim, offset, interaction) in [
        (1, 1.0, 1.0),
        (3, 1.0, 1.0),
        (3, 7.0, 22.0),
        (3, 49.0, 15.0),
    ] {
        assert_scaled_singular_pivot_preserves_train::<f64>(first_dim, offset, interaction);
    }
}

#[test]
fn test_add_global_pivot_rejects_single_precision_roundoff() {
    assert_scaled_singular_pivot_preserves_train::<f32>(3, 41.0, 13.0);
    assert_scaled_singular_pivot_preserves_train::<num_complex::Complex32>(3, 41.0, 13.0);
}

#[test]
fn test_rebuild_aca_rejects_unequal_row_and_col_index_sets() {
    // Defense in depth for #1346: a desynchronized state must not be shortened
    // silently by zipping the two index lists.
    let f = |idx: &Vec<usize>| 1.0 / ((idx[0] + idx[1] + 2) as f64);
    let mut tci = TensorCI1::<f64>::from_function(&f, vec![4, 4], vec![0, 0]).unwrap();
    tci.i_set[1].push(vec![1]);

    let error = tci.rebuild_aca(0).unwrap_err();
    assert!(matches!(error, TCIError::DimensionMismatch { .. }));
    assert!(error.to_string().contains("row indices but"));
    assert!(error.to_string().contains("column indices"));
}

#[test]
fn tensorci1_build_pi_tracks_complex_subnormal_samples_with_stable_magnitude() {
    use num_complex::Complex32;

    let value = Complex32::new(2.3e-23, 2.3e-23);
    let mut tci = TensorCI1::<Complex32>::new(vec![2, 2]).unwrap();
    tci.pi_i_set[0] = IndexSet::from_vec(vec![vec![0]]);
    tci.pi_j_set[1] = IndexSet::from_vec(vec![vec![0]]);
    let f = |_idx: &MultiIndex| value;

    let pi = tci.build_pi(0, &f).unwrap();

    assert_eq!(pi[[0, 0]], value);
    assert_eq!(
        tci.max_sample_value,
        (value.re as f64).hypot(value.im as f64)
    );
}
