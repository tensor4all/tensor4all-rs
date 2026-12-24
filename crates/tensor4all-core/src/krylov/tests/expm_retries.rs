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
fn an_unreachable_tolerance_is_an_error() {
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

fn diagonal_error(
    output: &IdxTensor,
    initial: &[f64],
    diagonal: &[f64],
    exponent: Complex64,
) -> f64 {
    let actual = output.to_vec::<Complex64>().unwrap_or_else(|_| {
        let real = output.to_vec::<f64>().unwrap();
        real.iter().map(|&x| Complex64::new(x, 0.0)).collect()
    });
    actual
        .iter()
        .zip(diagonal.iter().zip(initial))
        .map(|(value, (&d, &x))| (*value - x * (exponent * d).exp()).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Evolve under a diagonal operator; check that no application is discarded and
/// that the reported estimate covers the error of all substeps together.
fn check_substeps(
    initial: &[f64],
    diagonal: &[f64],
    exponent: Complex64,
    options: &HermitianKrylovExpmOptions,
) -> HermitianKrylovExpmResult<IdxTensor> {
    let index = DynIndex::new_dyn(diagonal.len());
    let start = IdxTensor::from_dense(vec![index], initial.to_vec()).unwrap();
    let mut calls = 0;
    let result = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| {
            calls += 1;
            apply_diagonal(x, diagonal)
        },
        exponent,
        &start,
        options,
    )
    .unwrap();
    assert!(result.converged);
    assert!(
        result.time_splits > 1,
        "the case must need several substeps"
    );
    assert_eq!(calls, result.matvecs, "no application may be discarded");
    assert_eq!(result.iterations, result.matvecs);
    let error = diagonal_error(&result.output, initial, diagonal, exponent);
    let size = start.norm().unwrap().max(result.output.norm().unwrap());
    assert!(
        error <= result.error_estimate + 2.0e-13 * size,
        "exponent={exponent}: error {error:e} exceeds estimate {:e}",
        result.error_estimate
    );
    result
}

fn uniform_levels(size: usize, width: f64) -> (Vec<f64>, Vec<f64>) {
    let entry = 1.0 / (size as f64).sqrt();
    let diagonal = (0..size)
        .map(|i| -width * i as f64 / (size - 1) as f64)
        .collect();
    (vec![entry; size], diagonal)
}

#[test]
fn the_error_of_all_substeps_together_stays_within_tol() {
    let (initial, diagonal) = uniform_levels(256, 200.0);
    for exponent in [
        Complex64::new(0.0, -1.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(3.0, -0.5),
    ] {
        for tol in [1.0e-4, 1.0e-8, 1.0e-11] {
            let options = HermitianKrylovExpmOptions {
                max_iter: 16,
                tol,
                ..Default::default()
            };
            let result = check_substeps(&initial, &diagonal, exponent, &options);
            assert!(
                result.error_estimate <= tol * (1.0 + 1.0e-12),
                "exponent={exponent} tol={tol:e}: {:e}",
                result.error_estimate
            );
        }
    }
}

#[test]
fn the_estimate_includes_growth_of_earlier_errors() {
    let (initial, diagonal) = uniform_levels(64, 60.0);
    let options = HermitianKrylovExpmOptions {
        max_iter: 12,
        tol: 1.0e-8,
        ..Default::default()
    };
    // The largest eigenvalue of `exponent * A` is 60.
    let result = check_substeps(&initial, &diagonal, Complex64::new(-1.0, 0.0), &options);
    let relative = result.error_estimate / result.output.norm().unwrap();
    assert!(relative <= 1.0e-7, "relative estimate {relative:e}");
}

#[test]
fn a_long_damped_step_takes_growing_substeps() {
    // Levels like those of a diffusion operator: the fast modes limit the first
    // substep only, because they have decayed after it.
    let (initial, levels) = uniform_levels(256, 1.0);
    let diagonal: Vec<f64> = levels.iter().map(|x| -x * x).collect();
    let options = HermitianKrylovExpmOptions {
        tol: 1.0e-10,
        ..Default::default()
    };
    let exponent = Complex64::new(2000.0, 0.0);
    let result = check_substeps(&initial, &diagonal, exponent, &options);
    // Twice as many equal substeps would still fail in the first one.
    let equal = 2 * result.time_splits;
    let start = IdxTensor::from_dense(vec![DynIndex::new_dyn(256)], initial).unwrap();
    let first = hermitian_krylov_expm_multiply(
        |x: &IdxTensor| apply_diagonal(x, &diagonal),
        exponent / equal as f64,
        &start,
        &HermitianKrylovExpmOptions {
            max_time_splits: 1,
            tol: options.tol / equal as f64,
            ..options.clone()
        },
    );
    assert!(first.is_err(), "{} substeps", result.time_splits);
}

#[test]
fn a_later_substep_that_is_harder_than_the_first_converges() {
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
    let options = HermitianKrylovExpmOptions {
        max_iter: 4,
        max_time_splits: 8,
        tol: 7.0e-4,
        ..Default::default()
    };
    let exponent = Complex64::new(0.9634589438846537, -1.5921113234781263);
    check_substeps(&initial_data, &diagonal, exponent, &options);
}
