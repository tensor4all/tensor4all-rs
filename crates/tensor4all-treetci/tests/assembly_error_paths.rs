//! Integration tests for `crossinterpolate2` input validation and error paths.

use tensor4all_treetci::{crossinterpolate2, DefaultProposer, TreeTciGraph, TreeTciOptions};

#[test]
fn crossinterpolate2_propagates_initial_callback_error() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |_| Err(anyhow::anyhow!("callback failed")),
        vec![2, 2],
        graph,
        vec![vec![0, 0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(error.to_string().contains("callback failed"));
}

#[test]
fn crossinterpolate2_accepts_empty_initial_pivots() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let result = crossinterpolate2::<f64, _, _, _, _>(
        |batch| Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()]),
        vec![2, 2],
        graph,
        vec![],
        TreeTciOptions {
            max_iter: 1,
            max_bond_dim: Some(2),
            ..TreeTciOptions::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    );
    assert!(
        result.is_ok(),
        "empty initial pivots should be accepted: {:?}",
        result.as_ref().err()
    );
}

#[test]
fn crossinterpolate2_rejects_local_dimension_mismatch() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |_| Ok::<_, anyhow::Error>(vec![1.0]),
        vec![2],
        graph,
        vec![vec![0, 0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(error.to_string().contains("local_dims length"));
}

#[test]
fn crossinterpolate2_rejects_initial_callback_length_mismatch() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |_| Ok::<_, anyhow::Error>(Vec::new()),
        vec![2, 2],
        graph,
        vec![vec![0, 0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(error.to_string().contains("initial evaluator returned"));
}

#[test]
fn crossinterpolate2_rejects_all_zero_initial_pivots() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |_| Ok::<_, anyhow::Error>(vec![0.0]),
        vec![2, 2],
        graph,
        vec![vec![0, 0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(error.to_string().contains("must not all evaluate to zero"));
}

#[test]
fn crossinterpolate2_rejects_non_finite_initial_samples() {
    use num_complex::Complex64;

    let graph = TreeTciGraph::linear_chain(2).unwrap();

    // Single infinite or NaN start value.
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let error = crossinterpolate2::<f64, _, _, _, _>(
            |batch| Ok::<_, anyhow::Error>(vec![bad; batch.n_points()]),
            vec![2, 2],
            graph.clone(),
            vec![vec![0, 0]],
            TreeTciOptions::default(),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("non-finite value or magnitude"),
            "{error}"
        );
    }

    // Mixed finite + NaN and finite + infinity start values.
    for bad in [f64::NAN, f64::INFINITY] {
        let error = crossinterpolate2::<f64, _, _, _, _>(
            |batch| {
                let mut vals = vec![1.0; batch.n_points()];
                if let Some(last) = vals.last_mut() {
                    *last = bad;
                }
                Ok::<_, anyhow::Error>(vals)
            },
            vec![2, 2],
            graph.clone(),
            vec![vec![0, 0], vec![1, 1]],
            TreeTciOptions::default(),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("initial pivot 1")
                && message.contains("non-finite value or magnitude"),
            "{message}"
        );
    }

    // Complex non-finite component and overflowing magnitude.
    for bad in [
        Complex64::new(f64::NAN, 1.0),
        Complex64::new(f64::MAX, f64::MAX),
    ] {
        let error = crossinterpolate2::<Complex64, _, _, _, _>(
            |batch| {
                let mut vals = vec![Complex64::new(1.0, 0.0); batch.n_points()];
                if let Some(last) = vals.last_mut() {
                    *last = bad;
                }
                Ok::<_, anyhow::Error>(vals)
            },
            vec![2, 2],
            graph.clone(),
            vec![vec![0, 0], vec![1, 1]],
            TreeTciOptions::default(),
            None,
            &DefaultProposer,
            &mut (),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("non-finite value or magnitude"),
            "{error}"
        );
    }
}

#[test]
fn crossinterpolate2_rejects_one_site_graph_with_two_site_limit() {
    let graph = TreeTciGraph::linear_chain(1).unwrap();
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |batch| Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()]),
        vec![2],
        graph,
        vec![vec![0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(error.to_string().contains("at least 2"), "{error}");
}

#[test]
fn crossinterpolate2_rejects_out_of_bounds_initial_pivot_before_evaluating() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let mut called = false;
    let error = crossinterpolate2::<f64, _, _, _, _>(
        |batch| {
            called = true;
            Ok::<_, anyhow::Error>(vec![1.0; batch.n_points()])
        },
        vec![2, 2],
        graph,
        vec![vec![2, 0]],
        TreeTciOptions::default(),
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap_err();
    assert!(!called, "evaluator must not run on out-of-bounds pivots");
    assert!(error.to_string().contains("out of bounds"), "{error}");
}

#[test]
fn crossinterpolate2_accepts_mixed_zero_and_nonzero_initial_pivots() {
    let graph = TreeTciGraph::linear_chain(2).unwrap();
    let result = crossinterpolate2::<f64, _, _, _, _>(
        |batch| {
            Ok::<_, anyhow::Error>(
                (0..batch.n_points())
                    .map(|p| {
                        let i = batch.get(0, p).unwrap();
                        let j = batch.get(1, p).unwrap();
                        if i == 1 && j == 1 {
                            2.5
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            )
        },
        vec![2, 2],
        graph,
        vec![vec![0, 0], vec![1, 1]],
        TreeTciOptions {
            tolerance: 1e-10,
            max_iter: 4,
            ..Default::default()
        },
        None,
        &DefaultProposer,
        &mut (),
    )
    .unwrap();
    assert_eq!(
        result.termination,
        tensor4all_treetci::TreeTciTermination::Converged
    );
    assert_eq!(result.ranks.last().copied(), Some(1));
}
