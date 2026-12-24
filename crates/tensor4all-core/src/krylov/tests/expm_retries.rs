use super::*;

fn apply_diagonal(x: &IdxTensor, diagonal: &[f64]) -> Result<IdxTensor> {
    if x.is_complex() {
        scale_vector_c64(x, diagonal)
    } else {
        let data = x
            .to_vec::<f64>()?
            .iter()
            .zip(diagonal)
            .map(|(&x, &d)| x * d)
            .collect();
        Ok(IdxTensor::from_dense(x.indices.clone(), data)?)
    }
}

#[test]
fn retries_reuse_original_krylov_basis_and_match_diagonal_exponential() {
    let size = 128;
    let index = DynIndex::new_dyn(size);
    let diagonal: Vec<_> = (0..size)
        .map(|i| -64.0 * i as f64 / (size - 1) as f64)
        .collect();
    let initial_entry = 1.0 / (size as f64).sqrt();
    let initial = make_vector_c64(vec![Complex64::new(initial_entry, 0.0); size], &index);
    let exponent = Complex64::new(0.0, -1.0);
    let options = HermitianKrylovExpmOptions {
        hermitian_tol: 1.0e-13,
        ..HermitianKrylovExpmOptions::default()
    };

    let mut calls = 0;
    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            calls += 1;
            scale_vector_c64(x, &diagonal)
        },
        exponent,
        &initial,
        &options,
    )
    .unwrap();
    assert!(result.time_splits > 1);
    eprintln!(
        "time_splits={}, actual_calls={calls}, accepted_calls={}",
        result.time_splits, result.matvecs
    );

    // The failed attempts start from `initial` and reach the iteration cap.
    // The accepted first step can use fewer of those already computed columns.
    let first = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &diagonal),
        exponent / result.time_splits as f64,
        &initial,
        &HermitianKrylovExpmOptions {
            max_time_splits: 1,
            ..options.clone()
        },
    )
    .unwrap();
    assert_eq!(
        calls,
        options.max_iter + result.matvecs - first.matvecs,
        "retries must not reapply the operator to the original Krylov basis"
    );

    let actual = result.output.to_vec::<Complex64>().unwrap();
    let error = actual
        .iter()
        .zip(&diagonal)
        .map(|(value, &d)| (*value - initial_entry * (exponent * d).exp()).norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!(error < 5.0e-12, "relative L2 error: {error:e}");
}

#[test]
fn retries_reuse_a_real_rank_two_basis_and_promote_later_steps() {
    let size = 64;
    let indices = vec![DynIndex::new_dyn(8), DynIndex::new_dyn(8)];
    let initial_entry = 1.0 / (size as f64).sqrt();
    let initial = IdxTensor::from_dense(indices, vec![initial_entry; size]).unwrap();
    let diagonal: Vec<_> = (0..size)
        .map(|i| -32.0 * i as f64 / (size - 1) as f64)
        .collect();
    let exponent = Complex64::new(0.0, -1.0);
    let options = HermitianKrylovExpmOptions {
        max_iter: 20,
        tol: 1.0e-10,
        hermitian_tol: 1.0e-13,
        ..HermitianKrylovExpmOptions::default()
    };
    let mut calls = 0;
    let mut saw_real = false;
    let mut saw_complex = false;
    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            calls += 1;
            saw_real |= !x.is_complex();
            saw_complex |= x.is_complex();
            apply_diagonal(x, &diagonal)
        },
        exponent,
        &initial,
        &options,
    )
    .unwrap();
    assert!(result.time_splits > 1);
    assert!(saw_real && saw_complex);
    let first = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_diagonal(x, &diagonal),
        exponent / result.time_splits as f64,
        &initial,
        &HermitianKrylovExpmOptions {
            max_time_splits: 1,
            ..options.clone()
        },
    )
    .unwrap();
    assert_eq!(calls, options.max_iter + result.matvecs - first.matvecs);

    let actual = result.output.to_vec::<Complex64>().unwrap();
    let error = actual
        .iter()
        .zip(&diagonal)
        .map(|(value, &d)| (*value - initial_entry * (exponent * d).exp()).norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!(error < 5.0e-10, "relative L2 error: {error:e}");
}

#[test]
fn cached_basis_can_extend_after_an_earlier_converged_step() {
    let index = DynIndex::new_dyn(6);
    let initial_data = vec![Complex64::new(1.0, 0.0); 6];
    let initial = make_vector_c64(initial_data.clone(), &index);
    let diagonal = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let options = HermitianKrylovExpmOptions {
        max_iter: 6,
        tol: 1.0e-6,
        ..HermitianKrylovExpmOptions::default()
    };
    let mut calls = 0;
    let mut apply = |x: &IdxTensor| {
        calls += 1;
        scale_vector_c64(x, &diagonal)
    };
    let mut workspace = None;
    let short = hermitian_krylov_expm_multiply_once(
        &mut apply,
        Complex64::new(0.0, -0.01),
        &initial,
        &options,
        &mut workspace,
    )
    .unwrap()
    .unwrap();
    let exponent = Complex64::new(0.0, -0.5);
    let extended = hermitian_krylov_expm_multiply_once(
        &mut apply,
        exponent,
        &initial,
        &options,
        &mut workspace,
    )
    .unwrap()
    .unwrap();

    assert!(extended.iterations > short.iterations);
    assert_eq!(calls, extended.iterations);
    let actual = extended.output.to_vec::<Complex64>().unwrap();
    for (value, &d) in actual.iter().zip(&diagonal) {
        assert!((*value - (exponent * d).exp()).norm() < 1.0e-10);
    }
}

#[test]
fn exhausted_schedules_reuse_the_initial_basis_and_still_report_error() {
    let index = DynIndex::new_dyn(3);
    let initial = make_vector_c64(vec![Complex64::new(1.0, 0.0); 3], &index);
    let diagonal = [1.0, 2.0, 3.0];
    let mut calls = 0;
    let err = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            calls += 1;
            scale_vector_c64(x, &diagonal)
        },
        Complex64::new(0.0, -1.0),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 1,
            max_time_splits: 3,
            tol: 0.0,
            ..HermitianKrylovExpmOptions::default()
        },
    )
    .unwrap_err();

    assert!(err.to_string().contains("max_time_splits=3"), "{err}");
    assert_eq!(calls, 1);
}

#[test]
fn retries_after_later_substep_fails_reuse_only_the_initial_state() {
    let diagonal = [
        -3.667565872423426,
        -2.641996514267295,
        -2.1853263339445217,
        -1.9559157516406964,
        0.9593073121597033,
        1.7024406902504605,
        1.755259208144368,
        4.24669963096715,
    ];
    let initial_data = [
        0.9707399064934368,
        0.209956606333143,
        0.10188612478789022,
        0.056571535783860906,
        0.0010153425458112536,
        0.0002198193585672101,
        0.0002388507902176921,
        4.712684175467358e-6,
    ];
    let index = DynIndex::new_dyn(diagonal.len());
    let initial = make_vector_c64(
        initial_data
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .collect(),
        &index,
    );
    let exponent = Complex64::new(0.9634589438846537, -1.5921113234781263);
    let options = HermitianKrylovExpmOptions {
        max_iter: 4,
        max_time_splits: 4,
        tol: 7.0e-4,
        ..HermitianKrylovExpmOptions::default()
    };
    let single_step = HermitianKrylovExpmOptions {
        max_time_splits: 1,
        ..options.clone()
    };
    let first_half = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &diagonal),
        exponent / 2.0,
        &initial,
        &single_step,
    )
    .unwrap();
    let second_half = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| scale_vector_c64(x, &diagonal),
        exponent / 2.0,
        &first_half.output,
        &single_step,
    );
    assert!(second_half.is_err(), "the second half must force a retry");

    let mut calls = 0;
    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            calls += 1;
            scale_vector_c64(x, &diagonal)
        },
        exponent,
        &initial,
        &options,
    )
    .unwrap();
    assert_eq!(result.time_splits, 4);
    // Four calls for the original basis, four for the rejected second half,
    // and the remaining three accepted quarter steps (four calls each). The
    // first quarter step accepts three of the four original columns.
    assert_eq!(result.matvecs, 15);
    assert_eq!(calls, 20);

    let mut replayed = initial;
    let mut replayed_matvecs = 0;
    let mut replayed_error = 0.0_f64;
    for _ in 0..result.time_splits {
        let step = hermitian_krylov_expm_multiply(
            |x: &IdxTensor| scale_vector_c64(x, &diagonal),
            exponent / result.time_splits as f64,
            &replayed,
            &single_step,
        )
        .unwrap();
        replayed = step.output;
        replayed_matvecs += step.matvecs;
        replayed_error = replayed_error.max(step.error_estimate);
    }
    let actual = result.output.to_vec::<Complex64>().unwrap();
    assert_eq!(actual, replayed.to_vec::<Complex64>().unwrap());
    assert_eq!(result.matvecs, replayed_matvecs);
    assert_eq!(result.error_estimate, replayed_error);
    let error = actual
        .iter()
        .zip(diagonal.iter().zip(initial_data))
        .map(|(value, (&d, x))| (*value - x * (exponent * d).exp()).norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!(error < 0.002, "absolute L2 error: {error:e}");
}
