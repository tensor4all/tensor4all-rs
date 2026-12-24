use super::*;

/// Diagonal and subdiagonal of a tridiagonal matrix that lives long enough to
/// be borrowed by the projection.
fn projected(n: usize, data: Vec<f64>) -> ProjectedExponential<'static> {
    let entry = |row: usize, col: usize| data[row + n * col];
    for col in 0..n {
        for row in 0..n {
            assert!(row.abs_diff(col) < 2 || entry(row, col) == 0.0);
            assert_eq!(entry(row, col), entry(col, row));
        }
    }
    let diagonal: Vec<f64> = (0..n).map(|i| entry(i, i)).collect();
    let subdiagonal: Vec<f64> = (1..n).map(|i| entry(i, i - 1)).collect();
    ProjectedExponential::new(diagonal.leak(), subdiagonal.leak()).unwrap()
}

#[test]
fn entries_that_break_the_hermitian_tridiagonal_form_are_rejected() {
    let c = Complex64::new;
    let entries = |column: &[Complex64]| tridiagonal_entries(column, 0.5, 1.0e-10);
    assert_eq!(
        entries(&[c(0.0, 0.0), c(0.5, 0.0), c(2.0, 0.0)]).unwrap(),
        (2.0, 0.5)
    );
    assert_eq!(
        tridiagonal_entries(&[c(3.0, 0.0)], 0.0, 0.0).unwrap(),
        (3.0, 0.0)
    );
    for (column, bad_row) in [
        ([c(0.1, 0.0), c(0.5, 0.0), c(2.0, 0.0)], 0),
        ([c(0.0, 0.0), c(0.7, 0.0), c(2.0, 0.0)], 1),
        ([c(0.0, 0.0), c(0.5, 0.1), c(2.0, 0.0)], 1),
        ([c(0.0, 0.0), c(0.5, 0.0), c(2.0, 0.1)], 2),
    ] {
        assert!(matches!(
            entries(&column),
            Err(HermitianEigenError::NonHermitian { row, col: 2, .. }) if row == bad_row
        ));
    }
}

/// The estimate with unit `beta` and `||x||` and no early exit.
fn full_estimate(projection: &ProjectedExponential, exponent: Complex64) -> f64 {
    projection.step_error(exponent, 1.0, 1.0, f64::INFINITY)
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs(),
        "actual {actual:e}, expected {expected:e}"
    );
}

#[test]
fn damped_single_vector_matches_the_exact_integral() {
    // k = 1: c_1(s) = exp(-d s), whose integral is (1 - exp(-d)) / d.
    let projection = projected(1, vec![-1.0]);
    for d in [1.0e-6_f64, 0.5, 1.0, 40.0, 1.0e4, 1.0e12, 1.0e300] {
        let estimate = full_estimate(&projection, Complex64::new(d, 0.0));
        // The estimate carries a factor |z| = d.
        assert_relative(estimate, -(-d).exp_m1(), 1.0e-3);
    }
}

#[test]
fn growing_single_vector_includes_the_later_amplification() {
    // The factors exp((1 - s) m) and c_1(s) = exp(m s) multiply to exp(m).
    let projection = projected(1, vec![2.0]);
    let estimate = full_estimate(&projection, Complex64::new(2.5, 0.0));
    assert_relative(estimate, 2.5 * 5.0_f64.exp(), 1.0e-12);
}

#[test]
fn oscillating_coefficient_does_not_cancel() {
    // T = [[0, 1], [1, 0]] gives |c_2(s)| = |sin(w s)|. Over whole periods the
    // signed integral vanishes; the integral of the modulus is 2 / pi.
    let projection = projected(2, vec![0.0, 1.0, 1.0, 0.0]);
    for periods in [1.0, 7.0, 200.0] {
        let w = 2.0 * std::f64::consts::PI * periods;
        for shift in [0.0, 1.0e3] {
            // A shift of T changes only the phase of c(s).
            let shifted = projected(2, vec![shift, 1.0, 1.0, shift]);
            let estimate = full_estimate(&shifted, Complex64::new(0.0, w));
            assert_relative(estimate, w * std::f64::consts::FRAC_2_PI, 5.0e-2);
        }
    }
    // Past the panel limit the rest of the step is bounded by |c_k| <= 1.
    let w = 1.0e9;
    let estimate = full_estimate(&projection, Complex64::new(0.0, w));
    assert!(estimate >= w * std::f64::consts::FRAC_2_PI && estimate <= 1.001 * w);
}

#[test]
fn first_column_and_estimate_agree_with_the_two_level_closed_form() {
    // c_2(s) = sinh(z s) for T = [[0, 1], [1, 0]]; for real z it keeps one sign
    // and the estimate is z int exp(z (1 - s)) sinh(z s) ds.
    let projection = projected(2, vec![0.0, 1.0, 1.0, 0.0]);
    let z = 1.7_f64;
    let column = projection.first_column(Complex64::new(z, 0.0)).unwrap();
    assert!((column[0] - z.cosh()).norm() < 1.0e-14);
    assert!((column[1] - z.sinh()).norm() < 1.0e-14);
    let expected = 0.5 * z * z.exp() - 0.5 * z.sinh();
    let estimate = full_estimate(&projection, Complex64::new(z, 0.0));
    assert_relative(estimate, expected, 1.0e-12);
}

#[test]
fn early_exit_returns_a_lower_bound_above_the_limit() {
    let projection = projected(1, vec![-1.0]);
    let exponent = Complex64::new(40.0, 0.0);
    let full = projection.step_error(exponent, 1.0, 1.0, f64::INFINITY);
    let partial = projection.step_error(exponent, 1.0, 1.0, 1.0e-12);
    assert!(partial > 1.0e-12 && partial <= full);
}

#[test]
fn unrepresentable_estimates_are_infinite_and_negligible_ones_stay_finite() {
    let growing = projected(1, vec![1.0]);
    for exponent in [
        Complex64::new(1.0e4, 0.0),
        Complex64::new(1.0e308, 1.0e308),
        Complex64::new(f64::INFINITY, 0.0),
    ] {
        assert_eq!(full_estimate(&growing, exponent), f64::INFINITY);
    }
    let zero = projected(1, vec![0.0]);
    let estimate = zero.step_error(Complex64::new(0.0, 1.0e200), 1.0e200, 1.0, 1.0);
    assert_eq!(estimate, f64::INFINITY);
    let damped = projected(1, vec![-1.0]);
    let estimate = damped.step_error(Complex64::new(1.0e4, 0.0), 0.0, 1.0, 0.0);
    assert_eq!(estimate, 0.0);
}

#[test]
fn taylor_and_spectral_integrals_agree() {
    let data = vec![1.0, 0.7, 0.0, 0.7, -0.5, 1.3, 0.0, 1.3, 0.2];
    let projection = projected(3, data);
    let (low, high) = (projection.eigenvalues[0], projection.eigenvalues[2]);
    for exponent in [
        Complex64::new(2.0, 0.0),
        Complex64::new(-2.0, 0.0),
        Complex64::new(0.0, 6.0),
        Complex64::new(1.5, -3.0),
        Complex64::new(-3.0, 1.5),
    ] {
        let (a, b) = (exponent.re * low, exponent.re * high);
        let growth = a.max(b).max(0.0);
        let center = 0.5 * (low + high);
        let frequency = exponent.im.abs() * 0.5 * (high - low);
        let shift = Complex64::new(a.min(b), exponent.im * center);
        let norm = growth - a.min(b) + frequency;
        let taylor = projection.taylor_integral(exponent, shift, norm, growth, f64::INFINITY);
        let spectral =
            projection.spectral_integral(exponent, center, growth, frequency, f64::INFINITY);
        assert_relative(taylor, spectral, 1.0e-2);
    }
}

#[test]
fn a_tiny_coefficient_is_resolved_under_strong_growth() {
    // T has zero diagonal and unit couplings, so exp(-s mu) |c_k(s)| is far
    // below epsilon for k = 30. The entries of exp(z T) are the differences
    // I_{k-1}(2 z) - I_{k+1}(2 z), here from their positive power series.
    let k = 30usize;
    let mut data = vec![0.0; k * k];
    for i in 1..k {
        data[i + k * (i - 1)] = 1.0;
        data[i - 1 + k * i] = 1.0;
    }
    let projection = projected(k, data);
    let z = 5.0_f64;
    let growth = z * projection.eigenvalues[k - 1];
    let coefficient = |s: f64| {
        // Path counting: k z^n / (((n - k + 1) / 2)! ((n + k + 1) / 2)!). The
        // walls beyond e_k remove paths; they enter only at relative order
        // (z s)^2 / k and are excluded by the 20 percent tolerance.
        let x = z * s;
        let mut term = (1..=k).fold(k as f64, |value, i| value * x / i as f64) / x;
        let mut sum = 0.0;
        for m in 0..60 {
            sum += term;
            term *= x * x / ((m + 1) as f64 * (m + 1 + k) as f64);
        }
        sum
    };
    let expected = z * gauss_legendre(0.0, 0.5, |s| ((1.0 - s) * growth).exp() * coefficient(s))
        + z * gauss_legendre(0.5, 1.0, |s| ((1.0 - s) * growth).exp() * coefficient(s));
    let estimate = full_estimate(&projection, Complex64::new(z, 0.0));
    assert!(expected < 1.0e-11 * growth.exp());
    assert_relative(estimate, expected, 0.2);
}

#[test]
fn ritz_ends_match_the_full_decomposition() {
    for n in [1usize, 2, 3, 17, 60] {
        for scale in [1.0e-8, 1.0, 1.0e8] {
            let diagonal: Vec<f64> = (0..n).map(|i| scale * (i as f64 * 1.7).sin()).collect();
            let subdiagonal: Vec<f64> = (1..n)
                .map(|i| {
                    scale
                        * if i % 11 == 0 {
                            0.0
                        } else {
                            (i as f64).cos().abs()
                        }
                })
                .collect();
            let (values, ends) =
                tridiagonal_eigen_rows(&diagonal, &subdiagonal, &[0, n - 1]).unwrap();
            let (reference, vectors) =
                ProjectedExponential::decompose(&diagonal, &subdiagonal).unwrap();
            // Compare spectral functions: they do not depend on order or sign.
            for (a, b) in values.iter().zip(&reference) {
                assert!((a - b).abs() <= 1.0e-13 * scale * n as f64);
            }
            for t in [0.3, 2.0] {
                let sum = |values: &[f64], end: &dyn Fn(usize) -> f64| -> f64 {
                    let term = |(j, &x): (usize, &f64)| (t * x / scale).cos() * end(j);
                    values.iter().enumerate().map(term).sum()
                };
                let actual = sum(&values, &|j| ends[0][j] * ends[1][j]);
                let expected = sum(&reference, &|j| vectors[[0, j]] * vectors[[n - 1, j]]);
                assert!((actual - expected).abs() < 1.0e-13 * n as f64, "n={n}");
            }
        }
    }
}

#[test]
fn a_nonfinite_projection_uses_the_backend_and_accepts_no_step() {
    for value in [f64::NAN, f64::INFINITY] {
        let (diagonal, subdiagonal) = ([1.0, value], [0.5]);
        assert!(tridiagonal_eigen_rows(&diagonal, &subdiagonal, &[0, 1]).is_none());
        let Ok(projection) = ProjectedExponential::new(&diagonal, &subdiagonal) else {
            continue;
        };
        // Also in an invariant subspace, where the residual is zero.
        for residual_norm in [0.0, 1.0] {
            for exponent in [Complex64::new(1.0, 0.0), Complex64::new(0.0, -1.0)] {
                let full = projection.full_step(exponent, residual_norm, 1.0, 1.0);
                assert!(!matches!(full, Ok(Some(_))));
                let longest = projection.longest_step(exponent, residual_norm, 1.0, 1.0);
                assert!(!matches!(longest, Ok(Some(_))));
            }
        }
    }
}
