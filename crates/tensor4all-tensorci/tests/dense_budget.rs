use std::cell::Cell;

use tensor4all_core::{DenseBudgetError, DenseElementBudget, DEFAULT_MAX_DENSE_ELEMENTS};
use tensor4all_simplett::AbstractTensorTrain;
use tensor4all_tensorci::{
    crossinterpolate2, PivotSearchStrategy, TCI2Options, TCIError, TensorCI2,
};

#[test]
fn full_pivot_search_rejects_candidate_matrix_over_budget_without_evaluating() {
    let calls = Cell::new(0usize);
    let f = |idx: &Vec<usize>| {
        calls.set(calls.get() + 1);
        ((idx[0] + 1) * (idx[1] + 2)) as f64
    };

    // With 1 initial pivot on [4, 5], |I| = 4 and |J| = 5 => 20 candidates.
    let options = TCI2Options {
        dense_budget: DenseElementBudget::new(19),
        max_iter: 1,
        nsearch: 0,
        report_cleanup_error: false,
        ..TCI2Options::default()
    };
    let error = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![4, 5],
        vec![vec![0, 0]],
        options,
    )
    .unwrap_err();

    // `crossinterpolate2` evaluates the single initial pivot once to seed
    // `max_sample_value`; the budget guard must reject before evaluating any of
    // the 20 candidate matrix entries.
    assert_eq!(
        calls.get(),
        1,
        "guard must reject before evaluating candidates"
    );
    assert!(
        matches!(
            error,
            TCIError::DenseBudget(DenseBudgetError::Exceeded {
                elements: 20,
                max_elements: 19,
                ..
            })
        ),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("20") && message.contains("19"),
        "error message must include actual and limit: {message}"
    );
}

#[test]
fn full_pivot_search_accepts_candidate_matrix_at_exact_budget_with_same_result() {
    let f = |idx: &Vec<usize>| ((idx[0] + 1) as f64) * ((idx[1] + 2) as f64);

    let reference = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![4, 5],
        vec![vec![0, 0]],
        TCI2Options {
            seed: Some(7),
            ..TCI2Options::default()
        },
    )
    .unwrap();

    let exact = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![4, 5],
        vec![vec![0, 0]],
        TCI2Options {
            seed: Some(7),
            dense_budget: DenseElementBudget::new(20),
            ..TCI2Options::default()
        },
    )
    .unwrap();

    assert_eq!(exact.tci.rank(), reference.tci.rank());
    let exact_tt = exact.tci.to_tensor_train().unwrap();
    let ref_tt = reference.tci.to_tensor_train().unwrap();
    for i in 0..4 {
        for j in 0..5 {
            let expected = f(&vec![i, j]);
            let got = exact_tt.evaluate(&[i, j]).unwrap();
            let ref_val = ref_tt.evaluate(&[i, j]).unwrap();
            assert!((got - expected).abs() < 1e-12);
            assert!((got - ref_val).abs() < 1e-12);
        }
    }
}

#[test]
fn full_pivot_search_rejects_oversized_default_budget_before_allocation() {
    let calls = Cell::new(0usize);
    let f = |idx: &Vec<usize>| {
        calls.set(calls.get() + 1);
        (idx[0] + idx[1] + 1) as f64
    };

    // 10_000 * 10_000 = 100_000_000 > DEFAULT_MAX_DENSE_ELEMENTS (16_777_216).
    let error = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![10_000, 10_000],
        vec![vec![0, 0]],
        TCI2Options::default(),
    )
    .unwrap_err();

    assert_eq!(
        calls.get(),
        1,
        "default budget must reject before evaluating the 100M candidate matrix"
    );
    assert!(
        matches!(
            error,
            TCIError::DenseBudget(DenseBudgetError::Exceeded {
                elements: 100_000_000,
                max_elements,
                ..
            }) if max_elements == DEFAULT_MAX_DENSE_ELEMENTS
        ),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("100000000") && message.contains(&DEFAULT_MAX_DENSE_ELEMENTS.to_string()),
        "error message must include actual and limit: {message}"
    );
}

#[test]
fn full_pivot_search_rejects_overflowing_candidate_matrix() {
    let calls = Cell::new(0usize);
    let f = |_: &Vec<usize>| {
        calls.set(calls.get() + 1);
        1.0
    };

    // Each side fits in `usize`, while their product overflows `usize`.
    let side = 1usize << (usize::BITS / 2);
    let error = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![side, side],
        vec![vec![0, 0]],
        TCI2Options {
            dense_budget: DenseElementBudget::unbounded(),
            ..TCI2Options::default()
        },
    )
    .unwrap_err();

    assert_eq!(calls.get(), 1);
    assert!(
        matches!(
            error,
            TCIError::DenseBudget(DenseBudgetError::Overflow { .. })
        ),
        "unexpected error: {error}"
    );
    assert!(
        error.to_string().contains("overflows usize"),
        "unexpected message: {error}"
    );
}

#[test]
fn full_pivot_search_batched_callback_not_called_when_over_budget() {
    let scalar_calls = Cell::new(0usize);
    let batch_calls = Cell::new(0usize);
    let f = |idx: &Vec<usize>| {
        scalar_calls.set(scalar_calls.get() + 1);
        (idx[0] + idx[1] + 1) as f64
    };
    let batched = |indices: &[Vec<usize>]| {
        batch_calls.set(batch_calls.get() + 1);
        indices
            .iter()
            .map(|idx| (idx[0] + idx[1] + 1) as f64)
            .collect()
    };

    let error = crossinterpolate2(
        f,
        Some(batched),
        vec![4, 5],
        vec![vec![0, 0]],
        TCI2Options {
            dense_budget: DenseElementBudget::new(19),
            max_iter: 1,
            nsearch: 0,
            report_cleanup_error: false,
            ..TCI2Options::default()
        },
    )
    .unwrap_err();

    assert_eq!(scalar_calls.get(), 1);
    assert_eq!(batch_calls.get(), 0);
    assert!(
        matches!(
            error,
            TCIError::DenseBudget(DenseBudgetError::Exceeded {
                elements: 20,
                max_elements: 19,
                ..
            })
        ),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("20") && message.contains("19"),
        "error message must include actual and limit: {message}"
    );
}

#[test]
fn full_pivot_search_guards_non_strictly_nested_growth_across_sweeps() {
    // Full-rank 3-site function on [3, 3, 3]: on the first bond |I| = 3, |J| = 3
    // (9 elements), then rank grows to 3 so the next bond needs 3*3 * 3 = 27
    // candidates (plus any non-strictly-nested history entries).
    let f = |idx: &Vec<usize>| {
        let x = idx[0] as f64;
        let y = idx[1] as f64;
        let z = idx[2] as f64;
        1.0 / (1.0 + x * x + 2.0 * y * y + 3.0 * z * z + x * y * z)
    };

    let error = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![3, 3, 3],
        vec![vec![0, 0, 0]],
        TCI2Options {
            tolerance: 1e-12,
            max_iter: 3,
            strictly_nested: false,
            dense_budget: DenseElementBudget::new(15),
            seed: Some(11),
            ..TCI2Options::default()
        },
    )
    .unwrap_err();

    match &error {
        TCIError::DenseBudget(DenseBudgetError::Exceeded {
            elements,
            max_elements: 15,
            ..
        }) => {
            assert!(*elements > 15);
            let message = error.to_string();
            assert!(
                message.contains(&elements.to_string()) && message.contains("15"),
                "error message must include actual and limit: {message}"
            );
        }
        other => panic!("expected DenseBudget::Exceeded with limit 15, got {other}"),
    }
}

#[test]
fn rook_pivot_search_is_not_blocked_by_full_candidate_dense_budget() {
    let f = |idx: &Vec<usize>| ((idx[0] + 1) as f64) * ((idx[1] + 2) as f64);

    let result = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
        f,
        None,
        vec![4, 5],
        vec![vec![0, 0]],
        TCI2Options {
            pivot_search: PivotSearchStrategy::Rook,
            dense_budget: DenseElementBudget::new(1),
            seed: Some(5),
            ..TCI2Options::default()
        },
    )
    .unwrap();

    let tt = result.tci.to_tensor_train().unwrap();
    for i in 0..4 {
        for j in 0..5 {
            let expected = f(&vec![i, j]);
            let got = tt.evaluate(&[i, j]).unwrap();
            assert!((got - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn sweep2site_enforces_full_candidate_dense_budget() {
    let calls = Cell::new(0usize);
    let f = |idx: &Vec<usize>| {
        calls.set(calls.get() + 1);
        (idx[0] + idx[1] + 1) as f64
    };

    let mut tci = TensorCI2::<f64>::new(vec![4, 5]).unwrap();
    tci.add_global_pivots(&[vec![0, 0]]).unwrap();
    let options = TCI2Options {
        dense_budget: DenseElementBudget::new(19),
        ..TCI2Options::default()
    };

    let error = tci
        .sweep2site::<_, fn(&[Vec<usize>]) -> Vec<f64>>(&f, &None, true, &options)
        .unwrap_err();

    assert_eq!(calls.get(), 0);
    assert!(
        matches!(
            error,
            TCIError::DenseBudget(DenseBudgetError::Exceeded {
                elements: 20,
                max_elements: 19,
                ..
            })
        ),
        "unexpected error: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("20") && message.contains("19"),
        "error message must include actual and limit: {message}"
    );
}
