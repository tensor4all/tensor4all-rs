use super::*;
use crate::error::TCIError;
use crate::globalpivot::GlobalPivotSearchResult;
use rand::Rng as _;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tensor4all_simplett::AbstractTensorTrain;

#[test]
fn test_tci2_rejects_invalid_options_before_callback() {
    let invalid_tolerances = [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for tolerance in invalid_tolerances {
        let calls = Cell::new(0);
        let options = TCI2Options {
            tolerance,
            ..TCI2Options::default()
        };
        let error = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
            |_| {
                calls.set(calls.get() + 1);
                1.0
            },
            None,
            vec![2, 2],
            vec![vec![0, 0]],
            options,
        )
        .unwrap_err();
        assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
        assert_eq!(calls.get(), 0);
    }

    for margin in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let options = TCI2Options {
            tol_margin_global_search: margin,
            ..TCI2Options::default()
        };
        let error = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
            |_| 1.0,
            None,
            vec![2, 2],
            vec![vec![0, 0]],
            options,
        )
        .unwrap_err();
        assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    }

    for options in [
        TCI2Options {
            max_iter: 0,
            ..TCI2Options::default()
        },
        TCI2Options {
            ncheck_history: 0,
            ..TCI2Options::default()
        },
        TCI2Options {
            max_bond_dim: Some(0),
            ..TCI2Options::default()
        },
    ] {
        let error = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
            |_| 1.0,
            None,
            vec![2, 2],
            vec![vec![0, 0]],
            options,
        )
        .unwrap_err();
        assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    }
}

#[test]
fn test_sweep2site_rejects_invalid_options_before_callback() {
    let mut tci = TensorCI2::<f64>::new(vec![2, 2]).unwrap();
    let calls = Cell::new(0);
    let options = TCI2Options {
        max_iter: 0,
        ..TCI2Options::default()
    };
    type BatchFn = fn(&[MultiIndex]) -> Vec<f64>;
    let batched: Option<BatchFn> = None;
    let error = tci
        .sweep2site(
            &|_| {
                calls.set(calls.get() + 1);
                1.0
            },
            &batched,
            true,
            &options,
        )
        .unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);
}

#[test]
fn test_tci2_raw_parameters_validate_before_callback() {
    let mut tci = TensorCI2::<f64>::new(vec![2, 2]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();
    let calls = Cell::new(0);
    let f = |_: &MultiIndex| {
        calls.set(calls.get() + 1);
        1.0
    };

    let error = tci
        .sweep1site(&f, true, f64::NAN, 0.0, 1, false)
        .unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);

    let error = tci.make_canonical(&f, 0.0, -1.0, 1).unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);

    let error = tci.make_canonical(&f, 0.0, 0.0, 0).unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);
}

#[test]
fn test_optimize_with_finder_rejects_invalid_options_before_callback() {
    let mut tci = TensorCI2::<f64>::new(vec![2, 2]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();
    let calls = Cell::new(0);
    let error = optimize_with_finder::<f64, _, fn(&[MultiIndex]) -> Vec<f64>, _>(
        tci,
        |_| {
            calls.set(calls.get() + 1);
            1.0
        },
        None,
        TCI2Options {
            tolerance: f64::INFINITY,
            ..TCI2Options::default()
        },
        DefaultGlobalPivotFinder::new(0, 0, 10.0),
    )
    .unwrap_err();
    assert!(matches!(error, TCIError::InvalidConfiguration { .. }));
    assert_eq!(calls.get(), 0);
}

#[test]
fn test_sweep1site_preserves_accuracy() {
    // Build a TCI2 for f(i,j,k) = (i+1)*(j+1)*(k+1)
    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 1) * (idx[2] + 1)) as f64;
    let local_dims = vec![3, 3, 3];
    let first_pivot = vec![vec![1, 1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        mut tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    // Perform a forward 1-site sweep with tensor updates
    tci.sweep1site(&f, true, 1e-14, 0.0, usize::MAX, true)
        .unwrap();

    // Verify accuracy is preserved
    let tt = tci.to_tensor_train().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let expected = ((i + 1) * (j + 1) * (k + 1)) as f64;
                let actual = tt.evaluate(&[i, j, k]).unwrap();
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "f({},{},{}) = {} but got {}",
                    i,
                    j,
                    k,
                    expected,
                    actual
                );
            }
        }
    }
}

#[test]
fn add_global_pivots_validates_batch_transactionally() {
    let mut tci = TensorCI2::<f64>::new(vec![2, 2]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();
    let before_i: Vec<Vec<MultiIndex>> = (0..tci.len())
        .map(|site| tci.i_set(site).to_vec())
        .collect();
    let before_j: Vec<Vec<MultiIndex>> = (0..tci.len())
        .map(|site| tci.j_set(site).to_vec())
        .collect();

    let error = tci
        .add_global_pivots(&[vec![1, 1], vec![2, 0]])
        .unwrap_err();
    assert!(matches!(error, TCIError::IndexOutOfBounds { .. }));
    let after_i: Vec<Vec<MultiIndex>> = (0..tci.len())
        .map(|site| tci.i_set(site).to_vec())
        .collect();
    let after_j: Vec<Vec<MultiIndex>> = (0..tci.len())
        .map(|site| tci.j_set(site).to_vec())
        .collect();
    assert_eq!(after_i, before_i);
    assert_eq!(after_j, before_j);
}

#[test]
fn test_make_canonical() {
    let f = |idx: &MultiIndex| idx[0] as f64 + idx[1] as f64 * 0.5 + idx[2] as f64 * 0.25;
    let local_dims = vec![4, 4, 4];
    let first_pivot = vec![vec![1, 1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult { mut tci, .. } = crossinterpolate2::<
        f64,
        _,
        fn(&[MultiIndex]) -> Vec<f64>,
    >(
        f, None, local_dims, first_pivot, options
    )
    .unwrap();

    // Add global pivots then canonicalize
    tci.add_global_pivots(&[vec![3, 3, 3], vec![0, 2, 1]])
        .unwrap();
    tci.make_canonical(&f, 1e-14, 0.0, usize::MAX).unwrap();

    // Verify accuracy after canonicalization
    let tt = tci.to_tensor_train().unwrap();
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                let expected = f(&vec![i, j, k]);
                let actual = tt.evaluate(&[i, j, k]).unwrap();
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "f({},{},{}) = {} but got {}",
                    i,
                    j,
                    k,
                    expected,
                    actual
                );
            }
        }
    }
}

#[test]
fn test_fill_site_tensors() {
    let f = |idx: &MultiIndex| (idx[0] + idx[1] + 1) as f64;
    let local_dims = vec![3, 3];
    let first_pivot = vec![vec![1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult { mut tci, .. } = crossinterpolate2::<
        f64,
        _,
        fn(&[MultiIndex]) -> Vec<f64>,
    >(
        f, None, local_dims, first_pivot, options
    )
    .unwrap();

    // Fill site tensors from function
    tci.fill_site_tensors(&f).unwrap();

    // Verify site tensors have correct dimensions
    for p in 0..tci.len() {
        let t = tci.site_tensor(p);
        assert!(t.left_dim() > 0);
        assert!(t.right_dim() > 0);
        assert_eq!(t.site_dim(), 3);
    }
}

#[test]
fn test_tensorci2_new() {
    let tci = TensorCI2::<f64>::new(vec![2, 3, 2]).unwrap();
    assert_eq!(tci.len(), 3);
    assert_eq!(tci.local_dims(), &[2, 3, 2]);
}

#[test]
fn test_tensorci2_requires_two_sites() {
    let result = TensorCI2::<f64>::new(vec![2]);
    assert!(result.is_err());
}

#[test]
fn test_crossinterpolate2_constant() {
    let f = |_: &MultiIndex| 1.0f64;
    let local_dims = vec![2, 2];
    let first_pivot = vec![vec![0, 0]];
    let options = TCI2Options::default();

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    assert_eq!(tci.len(), 2);
    assert!(tci.rank() >= 1);
}

#[test]
fn test_crossinterpolate2_reports_convergence_and_rank_cap_separately() {
    let options = |max_bond_dim| TCI2Options {
        max_bond_dim,
        ncheck_history: 1,
        nsearch: 0,
        max_nglobal_pivot: 0,
        ..TCI2Options::default()
    };

    let converged = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        |_| 1.0,
        None,
        vec![2, 2],
        vec![vec![0, 0]],
        options(None),
    )
    .unwrap();
    assert_eq!(converged.termination, TCI2Termination::Converged);

    let capped = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        |_| 1.0,
        None,
        vec![2, 2],
        vec![vec![0, 0]],
        options(Some(1)),
    )
    .unwrap();
    assert_eq!(capped.termination, TCI2Termination::MaxBondDimension);
}

#[test]
fn test_crossinterpolate2_with_batch_function() {
    // Use batch evaluation
    let f = |idx: &MultiIndex| (idx[0] + idx[1] + 1) as f64;
    let batched_f = |indices: &[MultiIndex]| -> Vec<f64> {
        indices
            .iter()
            .map(|idx| (idx[0] + idx[1] + 1) as f64)
            .collect()
    };

    let local_dims = vec![3, 3];
    let first_pivot = vec![vec![1, 1]];
    let options = TCI2Options::default();

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2(f, Some(batched_f), local_dims, first_pivot, options).unwrap();

    assert_eq!(tci.len(), 2);
}

#[test]
fn test_crossinterpolate2_rank2_function() {
    // f(i, j) = i + j
    let f = |idx: &MultiIndex| (idx[0] + idx[1]) as f64;
    let local_dims = vec![4, 4];
    let first_pivot = vec![vec![1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 10,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    // Should converge to rank 2
    assert!(tci.rank() <= 2, "Expected rank <= 2, got {}", tci.rank());

    // Verify full-grid reconstruction
    let tt = tci.to_tensor_train().unwrap();
    let mut max_error = 0.0f64;
    for i in 0..4 {
        for j in 0..4 {
            let expected = (i + j) as f64;
            let actual = tt.evaluate(&[i, j]).unwrap();
            max_error = max_error.max((actual - expected).abs());
        }
    }
    assert!(
        max_error < 1e-10,
        "Rank-2 reconstruction error too large: {max_error:.2e}"
    );
}

#[test]
fn test_crossinterpolate2_rank2_function_rook_search() {
    let f = |idx: &MultiIndex| (idx[0] + idx[1]) as f64;
    let local_dims = vec![4, 4];
    let first_pivot = vec![vec![1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 10,
        pivot_search: PivotSearchStrategy::Rook,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    assert!(tci.rank() <= 3, "Expected rank <= 3, got {}", tci.rank());
    let final_error = errors.last().copied().unwrap_or(f64::INFINITY);
    assert!(
        final_error < 0.1,
        "Expected small error, got {}",
        final_error
    );
}

/// Port of Julia test_tensorci2.jl: "pivoterrors".
#[test]
fn test_crossinterpolate2_pivot_errors_match_diagonal_values() {
    let diagonal = [1.0_f64, 1e-5, 0.0];
    let f = |idx: &MultiIndex| {
        if idx[0] == idx[1] {
            diagonal[idx[0]]
        } else {
            0.0
        }
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        vec![3, 3],
        vec![vec![0, 0]],
        TCI2Options {
            tolerance: 1e-8,
            ..TCI2Options::default()
        },
    )
    .unwrap();

    assert_eq!(tci.pivot_errors().len(), diagonal.len());
    for (&actual, &expected) in tci.pivot_errors().iter().zip(diagonal.iter()) {
        assert!((actual - expected).abs() < 1e-14);
    }
}

/// Wraps the default finder and marks the time its batched search spends in
/// the batch callback, so the callback can attribute each request to the
/// search or to a sweep.
struct SearchMarkingFinder {
    inner: DefaultGlobalPivotFinder,
    in_search: Rc<Cell<bool>>,
}

impl GlobalPivotFinder for SearchMarkingFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn rand::RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        self.inner.find_global_pivots(input, f, abs_tol, rng)
    }

    fn find_global_pivots_batched<T, F, B>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        batched: &B,
        abs_tol: f64,
        rng: &mut dyn rand::RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        self.in_search.set(true);
        let result = self
            .inner
            .find_global_pivots_batched(input, f, batched, abs_tol, rng);
        self.in_search.set(false);
        result
    }
}

#[test]
fn test_crossinterpolate2_rook_search_uses_partial_batch_requests() {
    for rank_cap in [1, 2] {
        let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 1)) as f64;
        // Requests made while the global search runs, and all the others
        // (the sweeps), one entry per batch.
        let in_search = Rc::new(Cell::new(false));
        let search_batches = Rc::new(RefCell::new(Vec::<Vec<MultiIndex>>::new()));
        let sweep_batches = Rc::new(RefCell::new(Vec::<Vec<MultiIndex>>::new()));
        let batched_f = {
            let in_search = Rc::clone(&in_search);
            let search_batches = Rc::clone(&search_batches);
            let sweep_batches = Rc::clone(&sweep_batches);
            move |indices: &[MultiIndex]| -> Vec<f64> {
                let log = if in_search.get() {
                    &search_batches
                } else {
                    &sweep_batches
                };
                log.borrow_mut().push(indices.to_vec());
                indices
                    .iter()
                    .map(|idx| ((idx[0] + 1) * (idx[1] + 1)) as f64)
                    .collect()
            }
        };

        let local_dims = vec![8, 8];
        let first_pivot = vec![vec![0, 0]];
        let options = TCI2Options {
            max_iter: 1,
            max_bond_dim: Some(rank_cap),
            pivot_search: PivotSearchStrategy::Rook,
            seed: Some(9),
            ..Default::default()
        };

        // The same setup as `crossinterpolate2`, with a finder that marks the
        // search; the guard below compares it with the plain run.
        let finder = SearchMarkingFinder {
            inner: DefaultGlobalPivotFinder::new(
                options.nsearch,
                options.max_nglobal_pivot,
                options.tol_margin_global_search,
            ),
            in_search: Rc::clone(&in_search),
        };
        let mut rng = seeded_rng(options.seed);
        let crate::TCI2OptimizationResult {
            tci, ranks, errors, ..
        } = crossinterpolate2_with_finder_linalg(
            f,
            Some(batched_f),
            local_dims.clone(),
            first_pivot.clone(),
            options.clone(),
            finder,
            &mut rng,
            &mut TciLinalg::Global,
        )
        .unwrap();

        let plain = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
            f,
            None,
            local_dims,
            first_pivot,
            options,
        )
        .unwrap();
        assert_eq!(ranks, plain.ranks);
        assert_eq!(errors, plain.errors);
        let (values, _) = tci.to_tensor_train().unwrap().full_tensor().unwrap();
        let (plain_values, _) = plain.tci.to_tensor_train().unwrap().full_tensor().unwrap();
        assert_eq!(values, plain_values);

        // The sweeps still request partial batches only.
        let sweep_batches = sweep_batches.borrow();
        let max_batch = sweep_batches.iter().map(Vec::len).max().unwrap_or(0);
        let total_requested: usize = sweep_batches.iter().map(Vec::len).sum();
        assert!(
            max_batch < 64,
            "rook search should request partial batches, got full batch of {max_batch} entries",
        );
        // A rank cap reports the largest remaining residual, which evaluates
        // every unselected entry. Both caps can therefore touch all entries,
        // but only in partial batches.
        assert!(total_requested <= 64);

        // The global search's batches are a distinct set: every one is
        // non-empty and is a walk start or one coordinate scan (all points
        // equal but at one site, `8 - 1` of them).
        let search_batches = search_batches.borrow();
        assert!(!search_batches.is_empty());
        for batch in search_batches.iter() {
            assert!(!batch.is_empty());
            if batch.len() == 1 {
                continue;
            }
            assert_eq!(batch.len(), 7, "{batch:?}");
            let varying: Vec<usize> = (0..2)
                .filter(|&site| batch.iter().any(|p| p[site] != batch[0][site]))
                .collect();
            assert_eq!(varying.len(), 1, "{batch:?}");
        }
        assert!(search_batches.iter().any(|batch| batch.len() == 1));
        assert!(search_batches.iter().any(|batch| batch.len() == 7));
        for (offset, value) in values.iter().enumerate() {
            let expected = ((offset % 8 + 1) * (offset / 8 + 1)) as f64;
            assert!((value - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn test_crossinterpolate2_rook_search_rejects_bad_batch_length() {
    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 1)) as f64;
    let bad_batched_f = |_indices: &[MultiIndex]| -> Vec<f64> { vec![1.0] };
    let local_dims = vec![4, 4];
    let first_pivot = vec![vec![0, 0]];
    let options = TCI2Options {
        max_iter: 1,
        max_bond_dim: Some(2),
        pivot_search: PivotSearchStrategy::Rook,
        ..Default::default()
    };

    let result = crossinterpolate2(f, Some(bad_batched_f), local_dims, first_pivot, options);
    assert!(matches!(result, Err(TCIError::InvalidOperation { .. })));
}

#[test]
fn test_crossinterpolate2_full_search_rejects_bad_batch_length() {
    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 1)) as f64;
    let bad_batched_f = |_indices: &[MultiIndex]| -> Vec<f64> { vec![1.0] };
    let local_dims = vec![4, 4];
    let first_pivot = vec![vec![0, 0]];
    let options = TCI2Options {
        max_iter: 1,
        max_bond_dim: Some(2),
        pivot_search: PivotSearchStrategy::Full,
        ..Default::default()
    };

    let result = crossinterpolate2(f, Some(bad_batched_f), local_dims, first_pivot, options);
    assert!(matches!(result, Err(TCIError::InvalidOperation { .. })));
}

#[test]
fn test_crossinterpolate2_3sites_constant() {
    // 3-site constant function: f(i, j, k) = 1.0
    let f = |_: &MultiIndex| 1.0f64;
    let local_dims = vec![2, 2, 2];
    let first_pivot = vec![vec![0, 0, 0]];
    let options = TCI2Options::default();

    let result = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    );

    assert!(
        result.is_ok(),
        "crossinterpolate2 failed: {:?}",
        result.err()
    );
    let crate::TCI2OptimizationResult { tci, .. } = result.unwrap();

    assert_eq!(tci.len(), 3);
    assert!(tci.rank() >= 1);

    // Verify site tensor dimensions
    for p in 0..tci.len() {
        let t = tci.site_tensor(p);
        assert!(t.left_dim() > 0, "Site {} left_dim should be > 0", p);
        assert!(t.right_dim() > 0, "Site {} right_dim should be > 0", p);
    }

    // Test to_tensor_train conversion
    let tt_result = tci.to_tensor_train();
    assert!(
        tt_result.is_ok(),
        "to_tensor_train failed: {:?}",
        tt_result.err()
    );

    let tt = tt_result.unwrap();
    assert_eq!(tt.len(), 3);

    // Verify TT can be evaluated
    let val = tt.evaluate(&[0, 0, 0]).unwrap();
    assert!((val - 1.0).abs() < 1e-10, "Expected 1.0, got {}", val);
}

#[test]
fn test_crossinterpolate2_4sites_product() {
    // 4-site product function: f(i, j, k, l) = (1+i) * (1+j) * (1+k) * (1+l)
    let f = |idx: &MultiIndex| {
        (1 + idx[0]) as f64 * (1 + idx[1]) as f64 * (1 + idx[2]) as f64 * (1 + idx[3]) as f64
    };
    let local_dims = vec![2, 2, 2, 2];
    let first_pivot = vec![vec![0, 0, 0, 0]];
    let options = TCI2Options::default();

    let result = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    );

    assert!(
        result.is_ok(),
        "crossinterpolate2 failed: {:?}",
        result.err()
    );
    let crate::TCI2OptimizationResult { tci, .. } = result.unwrap();

    assert_eq!(tci.len(), 4);

    // Test to_tensor_train conversion
    let tt_result = tci.to_tensor_train();
    assert!(
        tt_result.is_ok(),
        "to_tensor_train failed: {:?}",
        tt_result.err()
    );

    let tt = tt_result.unwrap();
    assert_eq!(tt.len(), 4);

    // Verify evaluations
    let val = tt.evaluate(&[0, 0, 0, 0]).unwrap();
    assert!((val - 1.0).abs() < 1e-10, "f(0,0,0,0) = 1, got {}", val);

    let val = tt.evaluate(&[1, 1, 1, 1]).unwrap();
    assert!((val - 16.0).abs() < 1e-10, "f(1,1,1,1) = 16, got {}", val);
}

#[test]
fn test_crossinterpolate2_5sites_constant() {
    // 5-site constant function
    let f = |_: &MultiIndex| 2.5f64;
    let local_dims = vec![2, 2, 2, 2, 2];
    let first_pivot = vec![vec![0, 0, 0, 0, 0]];
    let options = TCI2Options::default();

    let result = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    );

    assert!(
        result.is_ok(),
        "crossinterpolate2 failed: {:?}",
        result.err()
    );
    let crate::TCI2OptimizationResult { tci, .. } = result.unwrap();

    assert_eq!(tci.len(), 5);

    let tt_result = tci.to_tensor_train();
    assert!(
        tt_result.is_ok(),
        "to_tensor_train failed: {:?}",
        tt_result.err()
    );

    let tt = tt_result.unwrap();

    // Sum should be 2.5 * 2^5 = 80
    let sum = tt.sum().unwrap();
    assert!((sum - 80.0).abs() < 1e-8, "Expected sum=80, got {}", sum);
}

/// Regression test for issue #227:
/// crossinterpolate2 panics with NaN in LU for oscillatory functions (e.g. sin)
/// Reproduces the exact scenario from the issue: sin(10*x) on a quantics grid.
#[test]
fn test_crossinterpolate2_sin_quantics() {
    let r = 6;
    let local_dims = vec![2; r];

    // Quantics-to-coordinate mapping: indices [q0,..,q5] (each 0 or 1)
    // -> integer = sum q_i * 2^(R-1-i), coordinate x = integer / 2^R
    let f = |indices: &MultiIndex| -> f64 {
        let mut int_idx: usize = 0;
        for (i, &q) in indices.iter().enumerate() {
            int_idx += q * (1 << (r - 1 - i));
        }
        let x = int_idx as f64 / (1u64 << r) as f64;
        (10.0 * x).sin()
    };

    // Use [0,1,0,0,0,0] as initial pivot so f != 0
    // (x = 0.5, sin(10*0.5) = sin(5) ≈ -0.959)
    let first_pivot = vec![vec![0, 1, 0, 0, 0, 0]];
    let options = TCI2Options {
        tolerance: 1e-10,
        max_bond_dim: None,
        max_iter: 20,
        ..Default::default()
    };

    // This previously panicked with "NaN in L matrix" inside rrlu_mut
    let result = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    );

    assert!(
        result.is_ok(),
        "crossinterpolate2 failed for sin(10x): {:?}",
        result.err()
    );
}

#[test]
fn test_crossinterpolate2_rank2_full_grid_reconstruction() {
    // Reproduce issue #259: f(i,j) = i + j should be reconstructed exactly
    let f = |idx: &MultiIndex| (idx[0] + idx[1]) as f64;
    let local_dims = vec![4, 4];
    let first_pivot = vec![vec![1, 1]];
    let options = TCI2Options {
        tolerance: 1e-12,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();

    let mut max_error = 0.0f64;
    for i in 0..4 {
        for j in 0..4 {
            let expected = (i + j) as f64;
            let actual = tt.evaluate(&[i, j]).unwrap();
            max_error = max_error.max((actual - expected).abs());
        }
    }
    eprintln!("rank={} max_error={:.6e}", tci.rank(), max_error);
    assert!(
        max_error < 1e-10,
        "Full-grid reconstruction error too large: {max_error:.6e} (rank={})",
        tci.rank()
    );
}

/// Test non-strictly-nested mode and rook pivot search don't cause runtime errors.
/// Port of Julia test_tensorci2.jl: pivotsearch/strictlynested parameter variants.
#[test]
fn test_crossinterpolate2_non_strictly_nested() {
    let f = |idx: &MultiIndex| {
        let sum_sq: f64 = idx.iter().map(|&v| (v as f64).powi(2)).sum();
        1.0 / (sum_sq + 1.0)
    };
    let local_dims = vec![4; 3];
    let first_pivot = vec![vec![1; 3]];

    // Non-strictly-nested (default) with Full pivot search
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 10,
        strictly_nested: false,
        pivot_search: PivotSearchStrategy::Full,
        ..Default::default()
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims.clone(),
        first_pivot.clone(),
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();
    let val = tt.evaluate(&[0, 0, 0]).unwrap();
    assert!(
        (val - 1.0).abs() < 1e-6,
        "non-strictly-nested Full: f(0,0,0)={val}"
    );

    // Strictly-nested with Full pivot search
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 10,
        strictly_nested: true,
        pivot_search: PivotSearchStrategy::Full,
        ..Default::default()
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims.clone(),
        first_pivot.clone(),
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();
    let val = tt.evaluate(&[0, 0, 0]).unwrap();
    assert!(
        (val - 1.0).abs() < 1e-6,
        "strictly-nested Full: f(0,0,0)={val}"
    );

    // Non-strictly-nested with Rook pivot search
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 10,
        strictly_nested: false,
        pivot_search: PivotSearchStrategy::Rook,
        ..Default::default()
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims.clone(),
        first_pivot.clone(),
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();
    let val = tt.evaluate(&[0, 0, 0]).unwrap();
    assert!(
        (val - 1.0).abs() < 1e-6,
        "non-strictly-nested Rook: f(0,0,0)={val}"
    );

    // Strictly-nested with Rook pivot search
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 10,
        strictly_nested: true,
        pivot_search: PivotSearchStrategy::Rook,
        ..Default::default()
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();
    let val = tt.evaluate(&[0, 0, 0]).unwrap();
    assert!(
        (val - 1.0).abs() < 1e-6,
        "strictly-nested Rook: f(0,0,0)={val}"
    );
}

/// Port of Julia test: Lorentz MPS with Float64
/// From test_tensorci2.jl: coeff=1.0, localdims=fill(10, 5)
#[test]
fn test_crossinterpolate2_lorentz_f64() {
    // Lorentz function: 1/(sum(v^2) + 1)
    let f = |idx: &MultiIndex| {
        let sum_sq: f64 = idx.iter().map(|&v| (v as f64).powi(2)).sum();
        1.0 / (sum_sq + 1.0)
    };
    let local_dims = vec![10; 5];
    let first_pivot = vec![vec![1; 5]];
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims.clone(),
        first_pivot,
        options,
    )
    .unwrap();

    // Verify convergence
    let final_error = *errors.last().unwrap();
    assert!(
        final_error < 1e-6,
        "Lorentz f64 did not converge: error = {:.2e}",
        final_error
    );

    // Verify reconstruction at several points
    let tt = tci.to_tensor_train().unwrap();
    for indices in &[
        vec![0, 0, 0, 0, 0],
        vec![1, 2, 3, 4, 5],
        vec![9, 9, 9, 9, 9],
    ] {
        let expected = f(indices);
        let actual = tt.evaluate(indices).unwrap();
        let abs_err = (actual - expected).abs();
        assert!(
            abs_err < 1e-6,
            "Lorentz f64 error at {:?}: expected {}, got {}, err={}",
            indices,
            expected,
            actual,
            abs_err
        );
    }
}

/// Port of Julia test: Lorentz MPS with Complex64
/// From test_tensorci2.jl: coeff=0.5-1.0im
#[test]
fn test_crossinterpolate2_lorentz_c64() {
    use num_complex::Complex64;

    let coeff = Complex64::new(0.5, -1.0);
    let f = |idx: &MultiIndex| {
        let sum_sq: f64 = idx.iter().map(|&v| (v as f64).powi(2)).sum();
        coeff / Complex64::new(sum_sq + 1.0, 0.0)
    };
    let local_dims = vec![10; 5];
    let first_pivot = vec![vec![1; 5]];
    let options = TCI2Options {
        tolerance: 1e-8,
        max_iter: 20,
        max_bond_dim: None,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors,
        ..
    } = crossinterpolate2::<Complex64, _, fn(&[MultiIndex]) -> Vec<Complex64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    let final_error = *errors.last().unwrap();
    assert!(
        final_error < 1e-6,
        "Lorentz c64 did not converge: error = {:.2e}",
        final_error
    );

    // Verify reconstruction
    let tt = tci.to_tensor_train().unwrap();
    let test_idx = vec![1, 2, 3, 4, 5];
    let expected = f(&test_idx);
    let actual = tt.evaluate(&test_idx).unwrap();
    let abs_err = (actual - expected).norm();
    assert!(
        abs_err < 1e-6,
        "Lorentz c64 error: expected {}, got {}, err={}",
        expected,
        actual,
        abs_err
    );
}

/// Port of Julia test: convergence criterion
/// From test_tensorci2.jl: convergencecriterion function
#[test]
fn test_convergence_criterion() {
    // Not converged: too few history points
    assert_eq!(
        super::convergence_criterion(&[2], &[1e-10], &[0], 1e-8, 100, 3),
        None
    );

    // Converged: 3 iterations with low error, no global pivots, stable rank
    assert_eq!(
        super::convergence_criterion(&[5, 5, 5], &[1e-10, 1e-10, 1e-10], &[0, 0, 0], 1e-8, 100, 3,),
        Some(TCI2Termination::Converged)
    );

    // Normalized errors are compared with the configured relative tolerance,
    // not with an absolute tolerance rescaled by a large function magnitude.
    assert_eq!(
        super::convergence_criterion(&[5, 5, 5], &[1e-6, 1e-6, 1e-6], &[0, 0, 0], 1e-8, 100, 3,),
        None
    );

    // Not converged: global pivots still being added
    assert_eq!(
        super::convergence_criterion(&[5, 5, 5], &[1e-10, 1e-10, 1e-10], &[0, 1, 0], 1e-8, 100, 3,),
        None
    );

    // Reaching the rank cap is a limit, not convergence.
    assert_eq!(
        super::convergence_criterion(&[100, 100, 100], &[0.1, 0.1, 0.1], &[5, 5, 5], 1e-8, 100, 3,),
        Some(TCI2Termination::MaxBondDimension)
    );

    // Not converged: rank still growing
    assert_eq!(
        super::convergence_criterion(&[3, 4, 5], &[1e-10, 1e-10, 1e-10], &[0, 0, 0], 1e-8, 100, 3,),
        None
    );
}

/// Port of Julia test: global search with oscillatory function
/// From test_globalsearch.jl
#[test]
fn test_global_search_oscillatory() {
    use crate::globalsearch::estimate_true_error;

    // Oscillatory function on quantics grid
    let r = 10;
    let local_dims = vec![2; r];

    let f = |indices: &MultiIndex| -> f64 {
        let mut int_idx: usize = 0;
        for (i, &q) in indices.iter().enumerate() {
            int_idx += q * (1 << (r - 1 - i));
        }
        let x = int_idx as f64 / (1u64 << r) as f64;
        (-x).exp() + 1e-3 * (1000.0 * x).sin()
    };

    let first_pivot = vec![vec![0; r]];
    // Use non-zero initial pivot
    let options = TCI2Options {
        tolerance: 1e-4,
        max_iter: 20,
        max_bond_dim: None,
        normalize_error: false,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims,
        first_pivot,
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();

    // Estimate true error
    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(7);
    let pivot_errors = estimate_true_error(&tt, &f, 20, None, &mut rng).unwrap();

    // Verify errors are sorted in descending order
    for i in 0..pivot_errors.len().saturating_sub(1) {
        assert!(
            pivot_errors[i].1 >= pivot_errors[i + 1].1,
            "Errors not sorted at position {}: {} < {}",
            i,
            pivot_errors[i].1,
            pivot_errors[i + 1].1
        );
    }

    // Verify error consistency
    for (pivot, error) in &pivot_errors {
        let f_val = f(pivot);
        let tt_val = tt.evaluate(pivot).unwrap();
        let actual_error = (f_val - tt_val).abs();
        assert!(
            (actual_error - error).abs() < 1e-10,
            "Error inconsistency: reported={}, actual={}",
            error,
            actual_error
        );
    }
}

/// Port of Julia test_tensorci2.jl: "custom global pivot finder"
///
/// Tests that the GlobalPivotFinder trait can be implemented with a custom
/// strategy. Uses a random pivot finder (returns random multi-indices).
#[test]
fn test_custom_global_pivot_finder() {
    use crate::globalpivot::{GlobalPivotFinder, GlobalPivotSearchInput};

    // Custom finder: returns random pivots (same as Julia's CustomGlobalPivotFinder)
    struct RandomPivotFinder {
        npivots: usize,
    }

    impl GlobalPivotFinder for RandomPivotFinder {
        fn find_global_pivots<T, F>(
            &self,
            input: &GlobalPivotSearchInput<T>,
            _f: &F,
            _abs_tol: f64,
            rng: &mut dyn rand::RngCore,
        ) -> Result<crate::GlobalPivotSearchResult>
        where
            T: tensor4all_core::Scalar + tensor4all_simplett::TTScalar,
            F: Fn(&MultiIndex) -> T,
        {
            // Random pivots, no residual measured.
            Ok(crate::GlobalPivotSearchResult {
                pivots: (0..self.npivots)
                    .map(|_| {
                        input
                            .local_dims
                            .iter()
                            .map(|&d| rng.random_range(0..d))
                            .collect()
                    })
                    .collect(),
                max_sampled_error: 0.0,
            })
        }
    }

    // f(x) = exp(-x) on quantics grid with R=8 bits
    let r = 8;
    let local_dims = vec![2; r];
    let f = |indices: &MultiIndex| -> f64 {
        let mut int_idx: usize = 0;
        for (i, &q) in indices.iter().enumerate() {
            int_idx += q * (1 << (r - 1 - i));
        }
        let x = int_idx as f64 / (1u64 << r) as f64;
        (-x).exp()
    };

    // Use default crossinterpolate2 (which uses DefaultGlobalPivotFinder internally)
    let first_pivot = vec![vec![0; r], {
        let mut p = vec![0; r];
        p[0] = 1;
        p
    }];
    let options = TCI2Options {
        tolerance: 1e-4,
        max_iter: 10,
        max_bond_dim: None,
        normalize_error: false,
        ..Default::default()
    };

    let crate::TCI2OptimizationResult {
        tci,
        ranks: _ranks,
        errors: _errors,
        ..
    } = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        f,
        None,
        local_dims.clone(),
        first_pivot,
        options,
    )
    .unwrap();

    let tt = tci.to_tensor_train().unwrap();

    // Now test that the custom finder can be used to find pivots
    let finder = RandomPivotFinder { npivots: 10 };
    let input = GlobalPivotSearchInput {
        local_dims,
        current_tt: tt.clone(),
        max_sample_value: tci.max_sample_value(),
        i_set: (0..tci.len()).map(|p| tci.i_set(p).to_vec()).collect(),
        j_set: (0..tci.len()).map(|p| tci.j_set(p).to_vec()).collect(),
    };

    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(7);
    let pivots = finder
        .find_global_pivots(&input, &f, 1e-4, &mut rng)
        .unwrap()
        .pivots;

    // Custom finder should return npivots random pivots
    assert_eq!(pivots.len(), 10);
    for pivot in &pivots {
        assert_eq!(pivot.len(), r);
        for (i, &idx) in pivot.iter().enumerate() {
            assert!(idx < input.local_dims[i], "Index out of bounds at site {i}");
        }
    }

    // Verify the TT can evaluate at the custom pivots
    for pivot in &pivots {
        let tt_val = tt.evaluate(pivot).unwrap();
        let f_val = f(pivot);
        // Error should be bounded by tolerance
        assert!(
            (tt_val - f_val).abs() < 1e-2,
            "Large error at custom pivot {:?}: tt={}, f={}, err={}",
            pivot,
            tt_val,
            f_val,
            (tt_val - f_val).abs()
        );
    }
}

#[test]
fn test_optimize_with_finder_invokes_custom_finder() {
    use crate::globalpivot::{GlobalPivotFinder, GlobalPivotSearchInput};
    use std::cell::Cell;
    use std::rc::Rc;

    struct CountingFinder {
        calls: Rc<Cell<usize>>,
    }

    impl GlobalPivotFinder for CountingFinder {
        fn find_global_pivots<T, F>(
            &self,
            input: &GlobalPivotSearchInput<T>,
            _f: &F,
            _abs_tol: f64,
            _rng: &mut dyn rand::RngCore,
        ) -> Result<crate::GlobalPivotSearchResult>
        where
            T: tensor4all_core::Scalar + tensor4all_simplett::TTScalar,
            F: Fn(&MultiIndex) -> T,
        {
            self.calls.set(self.calls.get() + 1);
            Ok(crate::GlobalPivotSearchResult {
                pivots: vec![vec![input.local_dims[0] - 1, input.local_dims[1] - 1]],
                max_sampled_error: 0.0,
            })
        }
    }

    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 2)) as f64;
    let mut tci = TensorCI2::<f64>::new(vec![4, 4]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();

    let calls = Rc::new(Cell::new(0));
    let finder = CountingFinder {
        calls: Rc::clone(&calls),
    };
    let crate::TCI2OptimizationResult {
        tci,
        ranks,
        errors,
        termination,
        cleanup_error,
    } = optimize_with_finder::<f64, _, fn(&[MultiIndex]) -> Vec<f64>, _>(
        tci,
        f,
        None,
        TCI2Options {
            max_iter: 3,
            ncheck_history: 1,
            ..TCI2Options::default()
        },
        finder,
    )
    .unwrap();

    assert_eq!(ranks.len(), 3);
    assert_eq!(errors.len(), 3);
    assert!(tci.rank() >= 1);
    // One search per iteration plus the one that measures the returned state
    // after the cleanup sweep, which discards the pivots it finds (#1259).
    assert_eq!(calls.get(), 4);
    assert_eq!(cleanup_error, Some(0.0));
    assert_eq!(termination, TCI2Termination::MaxIterations);
}

#[test]
fn test_report_cleanup_error_false_keeps_the_search_count() {
    use crate::globalpivot::{GlobalPivotFinder, GlobalPivotSearchInput};

    struct CountingFinder {
        calls: Rc<Cell<usize>>,
    }

    impl GlobalPivotFinder for CountingFinder {
        fn find_global_pivots<T, F>(
            &self,
            _input: &GlobalPivotSearchInput<T>,
            _f: &F,
            _abs_tol: f64,
            _rng: &mut dyn rand::RngCore,
        ) -> Result<crate::GlobalPivotSearchResult>
        where
            T: tensor4all_core::Scalar + tensor4all_simplett::TTScalar,
            F: Fn(&MultiIndex) -> T,
        {
            self.calls.set(self.calls.get() + 1);
            Ok(crate::GlobalPivotSearchResult::default())
        }
    }

    let f = |idx: &MultiIndex| ((idx[0] + 1) * (idx[1] + 2)) as f64;
    let mut tci = TensorCI2::<f64>::new(vec![4, 4]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();

    let calls = Rc::new(Cell::new(0));
    let result = optimize_with_finder::<f64, _, fn(&[MultiIndex]) -> Vec<f64>, _>(
        tci,
        f,
        None,
        TCI2Options {
            max_iter: 3,
            report_cleanup_error: false,
            ..TCI2Options::default()
        },
        CountingFinder {
            calls: Rc::clone(&calls),
        },
    )
    .unwrap();

    assert_eq!(calls.get(), 3);
    // Not measured, which is not the same as a zero error.
    assert_eq!(result.cleanup_error, None);
}

#[test]
fn test_crossinterpolate2_numerically_zero_subdomain_issue598() {
    // Regression test for issue #598: when the evaluator is numerically zero
    // on a subdomain, the LU truncation can select zero pivots, emptying the
    // I/J sets and producing an invalid tensor train. The sweep must keep the
    // state valid (rank >= 1) and return a tensor train instead of failing
    // with "First tensor must have left dimension 1" or a dimension mismatch.
    const WEIGHTS: [f64; 3] = [1.3, 0.9, 0.9];
    const ALPHAS: [f64; 3] = [2.8, 5.4, 0.7];
    const CENTERS: [(f64, f64); 3] = [(0.4, 0.1), (3.8, -0.8), (-5.5, -2.1)];
    const BOX_L: f64 = 12.0;
    const R: usize = 10;
    const PREFIX: [usize; 2] = [2, 3];

    let eval_fused = |free_digits: &MultiIndex| -> f64 {
        let mut ix = 0u64;
        let mut iy = 0u64;
        for (n, &fused) in PREFIX.iter().chain(free_digits.iter()).enumerate() {
            let shift = R - 1 - n;
            ix |= ((fused & 1) as u64) << shift;
            iy |= (((fused >> 1) & 1) as u64) << shift;
        }
        let step = 2.0 * BOX_L / (1u64 << R) as f64;
        let (x, y) = (-BOX_L + ix as f64 * step, -BOX_L + iy as f64 * step);
        (0..3)
            .map(|i| {
                let (cx, cy) = CENTERS[i];
                WEIGHTS[i] * (-ALPHAS[i] * ((x - cx).powi(2) + (y - cy).powi(2))).exp()
            })
            .sum()
    };

    let local_dims = vec![4usize; R - PREFIX.len()];
    let options = TCI2Options {
        tolerance: 1e-8,
        max_bond_dim: Some(64),
        max_iter: 20,
        normalize_error: false,
        seed: Some(1),
        ..TCI2Options::default()
    };

    let result = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
        eval_fused,
        None,
        local_dims,
        Vec::new(),
        options,
    );

    let result = result.expect("crossinterpolate2 must not fail on a numerically zero subdomain");
    let tt = result.tci.to_tensor_train().expect("valid tensor train");
    // The subdomain is numerically zero (max |f| ~ 1e-20), so the valid
    // outcome is a rank-1 (near-zero) tensor train, not a shape error.
    assert_eq!(tt.link_dims(), vec![1; R - PREFIX.len() - 1]);
    assert_eq!(result.termination, crate::TCI2Termination::Converged);
}

/// A bond's previous pivots become the rook search's seeds, expressed as
/// positions in the combined candidate lists (`arrlu`'s `I0`/`J0`).
///
/// The halves of a pair come from two different lists, so a mapping that
/// dropped one without the other would silently pair a pivot row with another
/// wide column's index.
#[test]
fn seed_positions_pair_previous_pivots_by_position_in_the_combined_lists() {
    let multi = |values: &[usize]| values.iter().map(|&v| vec![v]).collect::<Vec<_>>();
    let previous_rows = multi(&[7, 3, 9]);
    let previous_cols = multi(&[4, 8, 6]);
    // The combined lists are the candidate rows and columns in their own order,
    // not the previous pivot order.
    let combined_rows = multi(&[1, 3, 5, 7, 9]);
    let combined_cols = multi(&[8, 6, 4, 2]);

    assert_eq!(
        super::seed_positions(
            &previous_rows,
            &previous_cols,
            &combined_rows,
            &combined_cols
        ),
        vec![(3, 2), (1, 0), (4, 1)],
        "pairs must follow the previous pivot order, not the combined order"
    );

    // A pivot whose row is gone loses its column too, so the remaining pairs
    // stay aligned.
    let combined_rows = multi(&[1, 3, 5, 9]);
    assert_eq!(
        super::seed_positions(
            &previous_rows,
            &previous_cols,
            &combined_rows,
            &combined_cols
        ),
        vec![(1, 0), (3, 1)]
    );

    // A candidate listed twice maps to its first position, as a linear scan
    // would, so indexing the lists does not change which entry is seeded.
    let duplicated_rows = multi(&[3, 7, 3, 9, 7]);
    let duplicated_cols = multi(&[6, 4, 8, 4, 6]);
    assert_eq!(
        super::seed_positions(
            &previous_rows,
            &previous_cols,
            &duplicated_rows,
            &duplicated_cols
        ),
        vec![(1, 1), (0, 2), (3, 0)]
    );

    // Nothing to seed from on the first sweep, and a half-written state must
    // not panic.
    assert!(super::seed_positions(&[], &[], &combined_rows, &combined_cols).is_empty());
    assert_eq!(
        super::seed_positions(&previous_rows[..1], &[], &combined_rows, &combined_cols),
        Vec::<(usize, usize)>::new()
    );
}

#[test]
fn rook_batch_requests_follow_block_order_and_skip_cached_entries() {
    let prefixes = [vec![1, 2], vec![3, 4]];
    let suffixes = [vec![5], vec![6], vec![7]];
    let calls = Cell::new(0);
    let batch = |indices: &[MultiIndex]| {
        let call = calls.get();
        calls.set(call + 1);
        let expected = match call {
            0 => vec![vec![3, 4, 7], vec![1, 2, 7], vec![3, 4, 5], vec![1, 2, 5]],
            1 => vec![vec![1, 2, 6], vec![3, 4, 6]],
            _ => panic!("unexpected batch {call}"),
        };
        assert_eq!(indices, expected);
        let pointers: HashSet<_> = indices.iter().map(|index| index.as_ptr()).collect();
        assert_eq!(pointers.len(), indices.len());
        indices
            .iter()
            .map(|index| (100 * index[0] + 10 * index[1] + index[2]) as f64)
            .collect()
    };
    let batch = Some(batch);
    let evaluator = LazyPiEvaluator::new(
        &prefixes,
        &suffixes,
        &|_| panic!("expected a batch request"),
        &batch,
        0.0,
    );
    let mut out = [0.0; 4];
    evaluator.fill_block(&[1, 0], &[2, 0], &mut out);
    assert_eq!(out, [347.0, 127.0, 345.0, 125.0]);
    evaluator.fill_block(&[0, 1], &[0, 1], &mut out);
    assert_eq!(out, [125.0, 345.0, 126.0, 346.0]);
    evaluator.fill_block(&[1, 0], &[1, 2], &mut out);
    assert_eq!(out, [346.0, 126.0, 347.0, 127.0]);
    assert_eq!(calls.get(), 2);
    assert_eq!(evaluator.sampled_max(), 347.0);
}

/// #1482: a smooth chain target at `Full` pivoting with an absolute tolerance
/// must either report `Converged` with a true error within the tolerance, or
/// not report `Converged`. It must not exhaust the iteration budget while the
/// true error sits just above the tolerance.
#[test]
fn test_tci2_full_verdict_matches_true_error_1482() {
    let l = 12usize;
    let n = 1usize << l;
    type Target = (&'static str, fn(f64) -> f64);
    let targets: [Target; 2] = [
        ("gaussian_cos", |t| {
            (-((t - 0.3) / 0.2).powi(2)).exp() * (2.0 * std::f64::consts::PI * 20.0 * t).cos()
        }),
        ("lorentz_sin", |t| {
            (7.0 * t).sin() / (1.0 + 25.0 * (t - 0.6) * (t - 0.6))
        }),
    ];
    for (name, g) in targets {
        let target = move |i: usize| g((i as f64 + 0.5) / n as f64);
        let i0 = (0..n)
            .max_by(|&a, &b| target(a).abs().total_cmp(&target(b).abs()))
            .unwrap();
        let p0: Vec<usize> = (0..l).map(|k| (i0 >> (l - 1 - k)) & 1).collect();
        for tolerance in [1e-6, 1e-8, 1e-10] {
            for seed in [1463u64, 1, 2, 3, 4, 5] {
                let r = crossinterpolate2::<f64, _, fn(&[MultiIndex]) -> Vec<f64>>(
                    |x: &MultiIndex| target(x.iter().fold(0, |a, &b| 2 * a + b)),
                    None,
                    vec![2; l],
                    vec![p0.clone()],
                    TCI2Options {
                        tolerance,
                        normalize_error: false,
                        max_iter: 20,
                        seed: Some(seed),
                        ..TCI2Options::default()
                    },
                )
                .unwrap();
                let tt = r.tci.to_tensor_train().unwrap();
                let true_error = (0..n)
                    .map(|i| {
                        let idx: Vec<usize> = (0..l).map(|s| (i >> (l - 1 - s)) & 1).collect();
                        (tt.evaluate(&idx).unwrap() - target(i)).abs()
                    })
                    .fold(0.0, f64::max);
                let ctx = format!(
                    "{name} tol={tolerance:e} seed={seed}: {:?}, true error {true_error:e}, errors {:?}",
                    r.termination, r.errors
                );
                if r.termination == TCI2Termination::Converged {
                    assert!(true_error <= tolerance, "false Converged: {ctx}");
                } else {
                    assert!(
                        true_error > 2.0 * tolerance,
                        "stalled just above tolerance: {ctx}"
                    );
                }
            }
        }
    }
}

/// Finder that measures the exact maximum residual over the whole grid.
///
/// The default finder samples `nsearch` walks, so the residual it reports is
/// itself sampled. Measuring the entire grid keeps this test's two error
/// numbers, the one the optimizer records and the one it recomputes, exactly
/// comparable: the only difference between them is the final cleanup sweep.
struct ExactGridMaxFinder;

impl crate::globalpivot::GlobalPivotFinder for ExactGridMaxFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &crate::globalpivot::GlobalPivotSearchInput<T>,
        f: &F,
        _abs_tol: f64,
        _rng: &mut dyn rand::RngCore,
    ) -> Result<crate::GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        Ok(crate::GlobalPivotSearchResult {
            // No pivots: the sweep alone has to move the interpolation here.
            pivots: Vec::new(),
            max_sampled_error: grid_max_residual(&input.current_tt, f, &input.local_dims),
        })
    }
}

fn grid_max_residual<T, F>(
    tt: &tensor4all_simplett::SimpleTensorTrain<T>,
    f: &F,
    dims: &[usize],
) -> f64
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
{
    let mut index = vec![0usize; dims.len()];
    let mut max = 0.0f64;
    loop {
        let residual = Scalar::abs_val(f(&index) - tt.evaluate(&index).unwrap());
        if residual > max {
            max = residual;
        }
        let mut site = dims.len();
        let mut carry = true;
        while site > 0 && carry {
            site -= 1;
            index[site] += 1;
            if index[site] < dims[site] {
                carry = false;
            } else {
                index[site] = 0;
            }
        }
        if carry {
            return max;
        }
    }
}

/// The error reported for a run must describe the tensor the run returns.
///
/// A run ends with a one-site cleanup sweep that rebuilds the index sets, and
/// the sweep history is recorded before it. On this input the cleanup drops a
/// pivot that `Rook` had kept, so the last history entry understates the
/// returned tensor by a factor 3.26 and the difference is invisible to a
/// caller that reads `errors.last()`. `cleanup_error` is measured on the
/// returned state and reproduces the exact grid residual to the last bit.
#[test]
fn test_cleanup_error_describes_returned_tensor_1259() {
    let dim = 24usize;
    let dims = vec![dim, dim];
    let f = |index: &MultiIndex| -> f64 {
        let n = dim as f64;
        let x = index[0] as f64 / n;
        let y = (index[1] as f64 + 0.5) / n;
        (-(x - y) * (x - y) / 0.02).exp() + 0.3 * (3.0 * x * y).cos()
    };

    let result =
        crate::optimize_with_finder_with_rng::<f64, _, fn(&[MultiIndex]) -> Vec<f64>, _, _>(
            {
                let mut tci = TensorCI2::<f64>::new(dims.clone()).unwrap();
                tci.add_global_pivots(&[vec![0, 0]]).unwrap();
                tci
            },
            f,
            None,
            TCI2Options {
                tolerance: 1e-3,
                max_iter: 20,
                pivot_search: PivotSearchStrategy::Rook,
                seed: Some(0),
                ..TCI2Options::default()
            },
            ExactGridMaxFinder,
            &mut rand_chacha::ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap();

    // Recompute the error of the returned tensor, independently of the run.
    let tt = result.tci.to_tensor_train().unwrap();
    let recomputed = grid_max_residual(&tt, &f, &dims);
    let normalization = result.tci.max_sample_value();
    let expected = recomputed / normalization;

    // No tolerance: the optimizer measures the same grid with the same
    // arithmetic, so the two numbers are identical, not merely close.
    let measured = result
        .cleanup_error
        .expect("report_cleanup_error defaults to true");
    assert_eq!(
        measured, expected,
        "cleanup_error {measured:e} vs {expected:e}"
    );
    // The literal is a regression pin, not a bit-exact value: the last digits
    // depend on the platform's floating-point kernels (they differ between
    // Linux and macOS), so it is compared to a relative 1e-9.
    assert!(
        (measured - 4.8751158988591603e-4).abs() <= 1e-9 * 4.8751158988591603e-4,
        "cleanup_error {measured:e} drifted from the pinned 4.8751158988591603e-4"
    );

    // The pre-cleanup history entry is not that number: on this input the
    // cleanup made the returned tensor 3.26 times worse than the last entry
    // claims.
    let recorded = *result.errors.last().expect("at least one sweep ran");
    assert!(
        (recorded - 1.4964546676451843e-4).abs() <= 1e-9 * 1.4964546676451843e-4,
        "recorded error {recorded:e} drifted from the pinned 1.4964546676451843e-4"
    );
    assert!(
        recorded * 3.0 < measured,
        "regression input no longer shows the gap: recorded {recorded:e}, returned {measured:e}"
    );

    // The history keeps one entry per iteration, so recording the cleanup
    // result does not shift `errors` against `ranks`.
    assert_eq!(result.errors.len(), result.ranks.len());
}

#[test]
fn tensorci2_abs_val_call_sites_handle_complex_subnormal_samples() {
    use num_complex::Complex32;

    let value = Complex32::new(2.3e-23, 2.3e-23);
    let expected = (value.re as f64).hypot(value.im as f64);
    let i_set = vec![vec![vec![]]];
    let j_set = vec![vec![vec![]]];
    let f = |_idx: &MultiIndex| value;

    assert_eq!(
        max_sample_over_index_sets::<Complex32, _>(&[1], &i_set, &j_set, &f),
        expected
    );

    let mut tci = TensorCI2::<Complex32>::new(vec![2, 2]).unwrap();
    update_max_sample_value(&mut tci, value);
    assert_eq!(tci.max_sample_value, expected);
}
