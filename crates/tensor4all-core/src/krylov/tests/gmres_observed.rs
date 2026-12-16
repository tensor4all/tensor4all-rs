use super::*;

/// The `diag(1, 2, 3, 4)` system of
/// `test_gmres_with_truncation_check_true_residual_consistency`.
fn diagonal_system() -> (IdxTensor, IdxTensor, [f64; 4]) {
    let idx = DynIndex::new_dyn(4);
    let b = make_vector_with_index(vec![1.0, 2.0, 3.0, 4.0], &idx);
    let x0 = make_vector_with_index(vec![0.0; 4], &idx);
    (b, x0, [1.0, 2.0, 3.0, 4.0])
}

fn bits(x: &IdxTensor) -> Vec<u64> {
    x.to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

/// Rounds every entry to a multiple of `1e-6`: a lossy truncation, so the
/// truncated residual differs from the exact one.
fn round_entries(x: &mut IdxTensor) -> Result<()> {
    let rounded: Vec<f64> = x
        .to_vec::<f64>()?
        .into_iter()
        .map(|v| (v * 1e6).round() / 1e6)
        .collect();
    *x = IdxTensor::from_dense(x.indices().to_vec(), rounded)?;
    Ok(())
}

#[test]
fn observed_gmres_with_an_always_continue_callback_matches_gmres_with_truncation() {
    let (b, x0, diag) = diagonal_system();
    let apply_a = |x: &IdxTensor| scale_vector_f64(x, &diag);
    let no_op = |_: &mut IdxTensor| -> Result<()> { Ok(()) };
    // max_iter 10 is the existing case (one restart); max_iter 1 restarts.
    for max_iter in [10, 1] {
        for check_true_residual in [false, true] {
            let options = GmresOptions {
                max_iter,
                rtol: 1e-10,
                max_restarts: 3,
                verbose: false,
                check_true_residual,
            };
            for (name, truncate) in [
                ("no-op", &no_op as &dyn Fn(&mut IdxTensor) -> Result<()>),
                ("rounding", &round_entries),
            ] {
                let case = format!("max_iter {max_iter}, check {check_true_residual}, {name}");
                let plain = gmres_with_truncation(apply_a, &b, &x0, &options, truncate).unwrap();
                let mut calls = 0;
                let observed =
                    gmres_with_truncation_observed(apply_a, &b, &x0, &options, truncate, |_, _| {
                        calls += 1;
                        ControlFlow::Continue(())
                    })
                    .unwrap();
                assert_eq!(bits(&observed.solution), bits(&plain.solution), "{case}");
                assert_eq!(observed.iterations, plain.iterations, "{case}");
                assert_eq!(
                    observed.residual_norm.to_bits(),
                    plain.residual_norm.to_bits(),
                    "{case}"
                );
                assert_eq!(observed.converged, plain.converged, "{case}");
                // One call per restart followed by another: none when the
                // first restart converges, max_restarts - 1 when none does.
                if max_iter == 1 {
                    assert!(!plain.converged, "{case}");
                    assert_eq!(calls, 2, "{case}");
                } else if name == "no-op" {
                    assert!(plain.converged, "{case}");
                    assert_eq!(calls, 0, "{case}");
                }
            }
        }
    }
}

#[test]
fn observed_gmres_break_after_restart_k_returns_that_iterate() {
    let (b, x0, diag) = diagonal_system();
    let apply_a = |x: &IdxTensor| scale_vector_f64(x, &diag);
    let options = GmresOptions {
        max_iter: 1,
        rtol: 1e-10,
        max_restarts: 50,
        verbose: false,
        check_true_residual: false,
    };

    let mut seen: Vec<(IdxTensor, GmresProgress)> = Vec::new();
    gmres_with_truncation_observed(apply_a, &b, &x0, &options, round_entries, |x, progress| {
        seen.push((x.clone(), progress));
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(seen.len(), 25);
    for (restart, (_, progress)) in seen.iter().enumerate() {
        assert_eq!(progress.restart, restart);
        assert_eq!(progress.iterations, restart + 1);
        assert!(progress.residual_norm >= options.rtol);
    }

    for k in [0, 2] {
        let mut calls = 0;
        let stopped =
            gmres_with_truncation_observed(apply_a, &b, &x0, &options, round_entries, |_, p| {
                calls += 1;
                if p.restart == k {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        let (iterate, progress) = &seen[k];
        assert_eq!(calls, k + 1, "k = {k}");
        assert!(!stopped.converged, "k = {k}");
        assert_eq!(bits(&stopped.solution), bits(iterate), "k = {k}");
        assert_eq!(stopped.iterations, progress.iterations, "k = {k}");
        assert_eq!(
            stopped.residual_norm.to_bits(),
            progress.residual_norm.to_bits(),
            "k = {k}"
        );
        // The reported residual is the truncated residual of the iterate.
        let mut r = b
            .axpby(
                AnyScalar::new_real(1.0),
                &apply_a(iterate).unwrap(),
                AnyScalar::new_real(-1.0),
            )
            .unwrap();
        round_entries(&mut r).unwrap();
        assert_eq!(
            (r.norm().unwrap() / b.norm().unwrap()).to_bits(),
            progress.residual_norm.to_bits(),
            "k = {k}"
        );
    }
}

#[test]
fn observed_gmres_break_after_a_false_convergence_returns_the_mid_restart_iterate() {
    // A = diag(1, 1e8): with `check_true_residual` the Arnoldi estimate passes
    // `rtol` at the second iteration while the true residual does not, so the
    // first restart ends early on the false-convergence path, after 2 <
    // `max_iter` iterations, and the second restart starts from the iterate
    // updated inside the first one rather than at the end of the cycle. The
    // second restart then converges.
    let idx = DynIndex::new_dyn(2);
    let b = make_vector_with_index(vec![1.0, 1.0], &idx);
    let x0 = make_vector_with_index(vec![0.0, 0.0], &idx);
    let diag = [1.0, 1e8];
    let apply_a = |x: &IdxTensor| scale_vector_f64(x, &diag);
    let no_op = |_: &mut IdxTensor| -> Result<()> { Ok(()) };
    let options = GmresOptions {
        max_iter: 5,
        rtol: 1e-12,
        max_restarts: 4,
        verbose: false,
        check_true_residual: true,
    };

    let mut seen: Vec<(IdxTensor, GmresProgress)> = Vec::new();
    let plain = gmres_with_truncation_observed(apply_a, &b, &x0, &options, no_op, |x, progress| {
        seen.push((x.clone(), progress));
        ControlFlow::Continue(())
    })
    .unwrap();
    assert!(plain.converged);
    assert_eq!(plain.iterations, 4);
    assert_eq!(seen.len(), 1);
    let (iterate, progress) = &seen[0];
    assert_eq!(progress.restart, 0);
    assert_eq!(progress.iterations, 2);
    assert!(progress.residual_norm >= options.rtol);

    let stopped = gmres_with_truncation_observed(apply_a, &b, &x0, &options, no_op, |_, _| {
        ControlFlow::Break(())
    })
    .unwrap();
    assert!(!stopped.converged);
    assert_eq!(bits(&stopped.solution), bits(iterate));
    assert_eq!(stopped.iterations, 2);
    assert_eq!(
        stopped.residual_norm.to_bits(),
        progress.residual_norm.to_bits()
    );
}
