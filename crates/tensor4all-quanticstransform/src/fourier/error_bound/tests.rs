use super::*;
use crate::fourier::dense_reference::{dense_dft, dense_operator, frobenius, spectral_norm};
use crate::fourier::uncompressed_fourier_cores;

struct DenseCheck {
    bound: FourierInterpolantErrorBound,
    /// `||A - F||_2` from a dense SVD of the left-to-right contraction.
    observed: f64,
    /// `||A - F||_F` of the same matrix, an upper bound on `observed`.
    observed_frobenius: f64,
    /// `||A_ltr - A_rtl||_F`: how much the dense contraction's own rounding
    /// moves the observed matrix.
    contraction_spread: f64,
}

fn dense_check(
    r: usize,
    options: &FourierOptions,
    certificate: &FourierBoundCertificate,
) -> DenseCheck {
    let cores = uncompressed_fourier_cores(r, options).unwrap();
    let ltr = dense_operator(&cores, true);
    let rtl = dense_operator(&cores, false);
    let dft = dense_dft(r, options.sign);
    let difference: Vec<_> = ltr.iter().zip(&dft).map(|(a, f)| a - f).collect();
    DenseCheck {
        bound: certificate.bound(r).unwrap(),
        observed: spectral_norm(1 << r, difference),
        observed_frobenius: frobenius(&ltr, &dft),
        contraction_spread: frobenius(&ltr, &rtl),
    }
}

/// Route A acceptance for #1777 and #1798: each of the two bounds (entrywise
/// and telescoped) holds on its own against the dense `||A - F||_2` for every
/// size up to `max_r`, and the ratio bound/observed is printed so that a
/// vacuous bound is visible.
fn assert_bound_holds_against_dense(options: FourierOptions, max_r: usize) {
    let certificate = FourierBoundCertificate::new(&options).unwrap();
    for r in 2..=max_r {
        let check = dense_check(r, &options, &certificate);
        let bound = &check.bound;
        eprintln!(
            "k={} sign={} R={r}: eps={:.3e} (entrywise {:.3e}, telescoped {:.3e}) observed={:.3e} \
             frobenius={:.3e} spread={:.1e} ratio={:.2e}",
            options.k,
            options.sign,
            bound.eps,
            bound.entrywise_eps,
            bound.telescoped_eps,
            check.observed,
            check.observed_frobenius,
            check.contraction_spread,
            bound.eps / check.observed,
        );
        assert_eq!(bound.eps, bound.entrywise_eps.min(bound.telescoped_eps));
        // The Frobenius norm bounds the spectral norm from above, so this is
        // the stricter form of `observed <= eps`. Adding the contraction
        // spread charges the dense check's own rounding against the bound.
        for (name, eps) in [
            ("entrywise", bound.entrywise_eps),
            ("telescoped", bound.telescoped_eps),
        ] {
            assert!(
                check.observed_frobenius + check.contraction_spread <= eps,
                "R={r}: ||A - F||_F = {:.3e} (+ spread {:.1e}) exceeds the {name} eps = {eps:.3e}",
                check.observed_frobenius,
                check.contraction_spread,
            );
        }
        assert!(check.observed <= check.observed_frobenius * (1.0 + 1e-12));
    }
}

#[test]
fn bound_holds_against_dense_dft_default_options() {
    assert_bound_holds_against_dense(FourierOptions::forward(), 8);
}

#[test]
fn bound_holds_against_dense_dft_inverse_sign() {
    assert_bound_holds_against_dense(FourierOptions::inverse(), 7);
}

#[test]
fn bound_holds_against_dense_dft_even_order_with_near_node_shortcut() {
    // Even k hits the `|x - c_alpha| < 1e-14` shortcut at points that are not
    // exactly nodes (lemma 2 of docs/design/fourier-mpo-error-bound.md).
    let options = FourierOptions {
        k: 12,
        ..FourierOptions::forward()
    };
    let certificate = FourierBoundCertificate::new(&options).unwrap();
    assert!(certificate.inexact_shortcut_entries > 0);
    assert_bound_holds_against_dense(options, 7);
}

#[test]
fn bound_holds_against_dense_dft_small_order_where_interpolation_dominates() {
    // At k = 6 the interpolation remainder, not rounding, sets the bound.
    let options = FourierOptions {
        k: 6,
        ..FourierOptions::forward()
    };
    let certificate = FourierBoundCertificate::new(&options).unwrap();
    assert!(certificate.interpolation_error > certificate.local_error / 2.0);
    assert_bound_holds_against_dense(options, 7);
}

#[test]
fn default_bound_is_not_vacuous_at_moderate_sizes() {
    // Regression guard on usefulness, not on correctness: with the default
    // k = 25 the bound stays far below 1 at the sizes in use (R12/R14).
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    for r in [12, 14, 16, 20, 30] {
        let bound = certificate.bound(r).unwrap();
        eprintln!(
            "k=25 R={r}: eps={:.3e} max_entry={:.3e} local={:.3e} interpolation={:.3e} max_H={:.4}",
            bound.eps,
            bound.max_entry_error,
            bound.local_error,
            bound.interpolation_error,
            bound.max_propagation
        );
    }
    let r12 = certificate.bound(12).unwrap();
    let r14 = certificate.bound(14).unwrap();
    assert!(r12.eps < 1e-9, "R=12 eps = {:.3e}", r12.eps);
    assert!(r14.eps < 1e-8, "R=14 eps = {:.3e}", r14.eps);
    assert!(r12.eps < r14.eps);
    // Rounding dominates: the interpolation term is many orders smaller.
    assert!(r12.interpolation_error < 1e-6 * r12.local_error);
}

#[test]
fn propagation_constants_do_not_grow_with_product_length() {
    // For k = 25 every enumerated product stays at one interpolation's
    // Lebesgue sum (about 3.01), so the block bound grows only through G(q).
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    let h = &certificate.propagation;
    assert!(h.len() >= 5);
    for &value in h {
        assert!((2.9..3.1).contains(&value), "H = {value}");
    }
    assert!((2.9..3.1).contains(&certificate.block_growth));
    // Beyond the enumerated lengths, H(m) <= G(q)^k H(m - k q).
    let p = h.len();
    let q = certificate.block_length;
    let extended = certificate.propagation_bound(p + 1);
    let expected = certificate.block_growth * h[p - q];
    assert!(extended >= expected && extended <= expected * (1.0 + 1e-8));
    assert_eq!(certificate.propagation_bound(0), 1.0);
    assert_eq!(certificate.propagation_bound(p), h[p - 1]);
}

#[test]
fn telescoped_bound_grows_like_sqrt_n() {
    // #1798: the telescoped bound charges each site's local error in the
    // operator norm of its exact prefix (a scaled unitary DFT) and the
    // Frobenius norm of the stored suffix. It grows like sqrt(N), without the
    // G(q)^(n/q) factor of the entrywise route (1.8x per bit near R = 40).
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    let telescoped: Vec<f64> = (10..=60)
        .step_by(10)
        .map(|r| certificate.bound(r).unwrap().telescoped_eps)
        .collect();
    for pair in telescoped.windows(2) {
        // Ten bits: at most 2^5 = 32 from sqrt(N), with room for the suffix
        // norms' slower drift; the entrywise route grows about 300x.
        let growth = pair[1] / pair[0];
        assert!(growth < 40.0, "{telescoped:?}");
    }
    let r50 = certificate.bound(50).unwrap();
    eprintln!(
        "k=25 R=50: entrywise {:.3e}, telescoped {:.3e}",
        r50.entrywise_eps, r50.telescoped_eps
    );
    assert!(r50.telescoped_eps < 1e-4);
    assert!(r50.entrywise_eps > 1e-2);
    // With the default options the telescoped bound is the smaller one from
    // R = 2 on; the minimum of the two is still what is charged.
    for r in 2..=12 {
        let bound = certificate.bound(r).unwrap();
        assert!(bound.telescoped_eps <= bound.entrywise_eps, "R={r}");
    }
}

#[test]
fn bound_matches_its_closed_form() {
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    for r in [2, 3, 10, 40] {
        let bound = certificate.bound(r).unwrap();
        let interior: f64 = (1..r.saturating_sub(1))
            .map(|m| certificate.propagation_bound(m))
            .sum();
        let delta = certificate.first_error * certificate.propagation_bound(r - 1)
            + certificate.local_error * interior
            + certificate.last_error;
        assert!(bound.max_entry_error >= delta);
        assert!(bound.max_entry_error <= delta * (1.0 + 1e-8));
        let sqrt_n = 2.0_f64.powi(r as i32).sqrt();
        assert!(bound.entrywise_eps >= sqrt_n * delta);
        assert!(bound.entrywise_eps <= sqrt_n * delta * (1.0 + 1e-8) + 1e-14);
        assert_eq!(bound.eps, bound.entrywise_eps.min(bound.telescoped_eps));
        assert!(bound.defect() >= 2.0 * bound.eps + bound.eps * bound.eps);
    }
}

#[test]
fn bound_rejects_unsupported_configurations() {
    let unnormalized = FourierOptions {
        normalize: false,
        ..FourierOptions::forward()
    };
    assert!(matches!(
        FourierBoundCertificate::new(&unnormalized),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    let invalid = FourierOptions {
        k: 0,
        ..FourierOptions::forward()
    };
    assert!(matches!(
        uncompressed_fourier_error_bound(4, &invalid),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    for r in [0, 1, MAX_SITES + 1, usize::MAX] {
        assert!(matches!(
            certificate.bound(r),
            Err(QuanticsTransformError::InvalidConfiguration { .. })
        ));
    }
}

#[test]
fn certificate_refuses_cores_it_did_not_analyze() {
    let options = FourierOptions::forward();
    let (grid, weights) = chebyshev_grid(options.k).unwrap();
    let mut bulk = build_dft_core_tensor(&grid, &weights, options.sign).unwrap();
    assert!(column_bounds(&grid, &weights, &bulk, options.sign).is_ok());
    bulk.data_mut()[7] += Complex64::new(1e-15, 0.0);
    assert!(matches!(
        column_bounds(&grid, &weights, &bulk, options.sign),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
}

#[test]
fn certificate_refuses_nodes_outside_its_assumptions() {
    let options = FourierOptions::forward();
    let (grid, weights) = chebyshev_grid(options.k).unwrap();
    let bulk = build_dft_core_tensor(&grid, &weights, options.sign).unwrap();

    let mut shifted = grid.clone();
    shifted[0] = 1e-300;
    assert!(check_nodes(&shifted, &weights).is_err());

    let mut unsorted = grid.clone();
    unsorted.swap(3, 4);
    assert!(check_nodes(&unsorted, &weights).is_err());

    let mut beyond = grid.clone();
    *beyond.last_mut().unwrap() = 1.5;
    assert!(check_nodes(&beyond, &weights).is_err());

    let mut infinite = weights.clone();
    infinite[2] = f64::INFINITY;
    assert!(check_nodes(&grid, &infinite).is_err());

    assert!(check_nodes(&grid, &weights).is_ok());
    assert!(column_bounds(&grid, &weights, &bulk, options.sign).is_ok());
}

mod heavy_dense {
    use super::*;

    /// The acceptance sizes R = 9 and 10 of #1777: a dense 1024 x 1024 SVD.
    #[test]
    #[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
    fn heavy_bound_holds_against_dense_dft_up_to_r10() {
        for options in [FourierOptions::forward(), FourierOptions::inverse()] {
            assert_bound_holds_against_dense(options, 10);
        }
    }
}

#[test]
fn certificate_binds_to_the_raw_cores_it_analyzed() {
    for options in [FourierOptions::forward(), FourierOptions::inverse()] {
        let certificate = FourierBoundCertificate::new(&options).unwrap();
        for r in [2, 3, 5] {
            let raw = crate::fourier::raw_fourier_cores(r, &options).unwrap();
            certificate.check_raw_cores(&raw).unwrap();
        }
    }
    let certificate = FourierBoundCertificate::new(&FourierOptions::forward()).unwrap();
    let mut raw = crate::fourier::raw_fourier_cores(4, &FourierOptions::forward()).unwrap();
    // Cores of the other sign were not analyzed by this certificate.
    let inverse = crate::fourier::raw_fourier_cores(4, &FourierOptions::inverse()).unwrap();
    assert!(certificate.check_raw_cores(&inverse).is_err());
    // A sign flip of a zero is caught: `==` would accept it.
    let index = raw[1].data().iter().position(|z| z.im == 0.0).unwrap();
    let z = raw[1].data()[index];
    raw[1].data_mut()[index] = Complex64::new(z.re, -z.im);
    assert_eq!(raw[1].data()[index], z);
    assert!(certificate.check_raw_cores(&raw).is_err());
    assert!(certificate.check_raw_cores(&raw[..1]).is_err());
}

mod exact_powers {
    //! The power helpers replace `f64::powi`, whose precision Rust does not
    //! specify. Each result is compared with the exact value as a big integer.
    use super::super::{mul_up, pow2_up, powi_up};
    use crate::fourier::trig_check::dyadic;
    use num_bigint::BigInt;
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// `x^n` as `(m, e)` with `x^n = m 2^e` exactly.
    fn exact_power(x: f64, n: usize) -> (BigInt, i64) {
        let (m, e) = dyadic(x);
        (m.pow(n as u32), e * n as i64)
    }

    /// `m1 2^e1` versus `m2 2^e2` for nonnegative values.
    fn compare(a: &(BigInt, i64), b: &(BigInt, i64)) -> std::cmp::Ordering {
        let low = a.1.min(b.1);
        let left = &a.0 << ((a.1 - low) as usize);
        let right = &b.0 << ((b.1 - low) as usize);
        left.cmp(&right)
    }

    /// `value >= exact`, and, when `exact >= 2^-1000` and `value` is finite,
    /// `value <= exact (1 + 8 n u)` with `n >= 1` the power (the documented
    /// `(1 + 7u)^n` with room to spare).
    fn check_upper(value: f64, exact: &(BigInt, i64), n: usize, what: &str) {
        if value.is_infinite() {
            // Only an overflow may give +inf: the exact value must be near or
            // above f64::MAX.
            let max = dyadic(f64::MAX * (1.0 - 1e-12));
            assert_ne!(compare(exact, &max), std::cmp::Ordering::Less, "{what}");
            return;
        }
        let got = dyadic(value);
        assert_ne!(
            compare(&got, exact),
            std::cmp::Ordering::Less,
            "{what}: {value:e} below the exact value"
        );
        let tiny = (BigInt::from(1), -1000);
        if compare(exact, &tiny) != std::cmp::Ordering::Less {
            // 8 u = 2^-50: value 2^50 <= exact (2^50 + n)
            let scaled_value = (&got.0 << 50, got.1);
            let scaled_exact = (
                &exact.0 * BigInt::from((1_u64 << 50) + n.max(1) as u64),
                exact.1,
            );
            assert_ne!(
                compare(&scaled_value, &scaled_exact),
                std::cmp::Ordering::Greater,
                "{what}: {value:e} too far above the exact value"
            );
        }
    }

    #[test]
    fn pow2_up_is_exact_in_range_and_an_upper_bound_outside() {
        for e in -1200_i64..=1200 {
            let value = pow2_up(e);
            if e > 1023 {
                assert_eq!(value, f64::INFINITY, "2^{e}");
            } else if e >= -1074 {
                assert_eq!(
                    compare(&dyadic(value), &(BigInt::from(1), e)),
                    std::cmp::Ordering::Equal,
                    "2^{e}"
                );
            } else {
                assert_eq!(value, f64::from_bits(1), "2^{e}");
            }
        }
        // The range the bound uses: sqrt(2^r) and its inverse up to MAX_SITES.
        let half = (super::super::MAX_SITES / 2) as i64;
        assert_eq!(pow2_up(half) * pow2_up(-half), 1.0);
    }

    #[test]
    fn mul_up_never_rounds_below_the_product() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x1777_0001);
        let mut checked = 0;
        while checked < 20_000 {
            // Any nonnegative finite pattern, from subnormal to huge.
            let a = f64::from_bits(rng.next_u64() >> 1);
            let b = f64::from_bits(rng.next_u64() >> 1);
            if !(a.is_finite() && b.is_finite()) {
                continue;
            }
            let (ma, ea) = dyadic(a);
            let (mb, eb) = dyadic(b);
            check_upper(
                mul_up(a, b),
                &(ma * mb, ea + eb),
                1,
                &format!("{a:e} * {b:e}"),
            );
            checked += 1;
        }
        // Underflow: products below the normal range, down to zero.
        for (a, b) in [
            (1e-160, 1e-160),
            (pow2_up(-600), pow2_up(-600)),
            (f64::from_bits(1), 0.5),
            (0.0, 3.0),
        ] {
            let (ma, ea) = dyadic(a);
            let (mb, eb) = dyadic(b);
            check_upper(
                mul_up(a, b),
                &(ma * mb, ea + eb),
                1,
                &format!("{a:e} * {b:e}"),
            );
        }
    }

    #[test]
    fn powi_up_bounds_the_exact_power_from_above() {
        let inv_factor = (1.0 / std::f64::consts::FRAC_1_SQRT_2) * (1.0 + 4.0 * super::super::U);
        let bases = [
            0.0,
            1.0,
            inv_factor,
            2.0 * (1.0 + 6.0 * super::super::U),
            1.0 + 1e-7,
            0.75,
            1.5,
            3.0,
            1e-3,
            2.9,
        ];
        for &x in &bases {
            for n in [0, 1, 2, 3, 6, 7, 26, 64, 100, 511, 512, 1000, 1024, 4096] {
                check_upper(powi_up(x, n), &exact_power(x, n), n, &format!("{x:e}^{n}"));
            }
        }
        // Overflow is +inf (the callers refuse it), never a finite low value.
        assert_eq!(powi_up(3.0, 1000), f64::INFINITY);
        assert_eq!(powi_up(f64::MAX, 2), f64::INFINITY);
        let mut rng = ChaCha8Rng::seed_from_u64(0x1777_0002);
        for _ in 0..300 {
            // Bases in [0.5, 4) and exponents up to 2048.
            let x = 0.5 + 3.5 * (rng.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
            let n = (rng.next_u64() % 2049) as usize;
            check_upper(powi_up(x, n), &exact_power(x, n), n, &format!("{x:e}^{n}"));
        }
    }
}

/// Source contract: the files that compute the certified bounds call no
/// floating-point function whose precision Rust leaves unspecified, because
/// assumption A1 of the design note covers only `+ - * /`, `sqrt` and
/// `mul_add`, which Rust documents as correctly rounded. Comments are skipped.
#[test]
fn the_bound_code_calls_only_correctly_rounded_functions() {
    const UNSPECIFIED: [&str; 30] = [
        "powi", "powf", "exp", "exp2", "exp_m1", "ln", "ln_1p", "log", "log2", "log10", "hypot",
        "cbrt", "sin", "cos", "tan", "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh",
        "tanh", "asinh", "acosh", "atanh", "norm", "arg", "to_polar", "gamma",
    ];
    let sources = [
        ("error_bound.rs", include_str!("../error_bound.rs")),
        (
            "compression_bound.rs",
            include_str!("../compression_bound.rs"),
        ),
        ("trig_check.rs", include_str!("../trig_check.rs")),
        ("gram.rs", include_str!("../gram.rs")),
    ];
    for (file, source) in sources {
        for (number, line) in source.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            for name in UNSPECIFIED {
                for call in [format!(".{name}("), format!("::{name}(")] {
                    assert!(
                        !code.contains(&call),
                        "{file}:{}: `{call}` has no precision guarantee in Rust; \
                         use IEEE operations with an explicit error bound",
                        number + 1
                    );
                }
            }
        }
    }
}
