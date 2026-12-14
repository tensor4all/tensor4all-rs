use super::*;
use crate::fourier::uncompressed_fourier_cores;
use tensor4all_core::{factorize, DynIndex, FactorizeOptions, IdxTensor, SvdTruncationPolicy};

/// Dense matrix of the operator the cores represent, rows indexed by the
/// output `s = sum_j s_j 2^(j-1)` and columns by the input
/// `t = sum_j t_j 2^(n-j)`, stored column-major.
///
/// Contracts left to right over prefixes; the result carries the rounding of
/// this contraction, which is reported separately by
/// [`dense_contraction_spread`].
fn dense_operator(cores: &[ColMajorArray<Complex64>], left_to_right: bool) -> Vec<Complex64> {
    let n = cores.len();
    let dim = 1usize << n;
    // state[(s_prefix, t_prefix)] is a row vector over the right bond.
    let mut states: Vec<(usize, usize, Vec<Complex64>)> =
        vec![(0, 0, vec![Complex64::new(1.0, 0.0)])];
    let order: Vec<usize> = if left_to_right {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    if left_to_right {
        for &j in &order {
            let core = &cores[j];
            let (left, right) = (core.shape()[0], core.shape()[2]);
            let mut next = Vec::with_capacity(states.len() * 4);
            for (s, t, v) in &states {
                for tau in 0..2 {
                    for sigma in 0..2 {
                        let mut w = vec![Complex64::new(0.0, 0.0); right];
                        for (beta, wb) in w.iter_mut().enumerate() {
                            for (alpha, va) in v.iter().enumerate().take(left) {
                                *wb +=
                                    va * core.data()[alpha + left * (2 * tau + sigma + 4 * beta)];
                            }
                        }
                        next.push((s | (tau << j), t | (sigma << (n - 1 - j)), w));
                    }
                }
            }
            states = next;
        }
    } else {
        // Right to left: a column vector over the left bond.
        for &j in &order {
            let core = &cores[j];
            let (left, right) = (core.shape()[0], core.shape()[2]);
            let mut next = Vec::with_capacity(states.len() * 4);
            for (s, t, v) in &states {
                for tau in 0..2 {
                    for sigma in 0..2 {
                        let mut w = vec![Complex64::new(0.0, 0.0); left];
                        for (alpha, wa) in w.iter_mut().enumerate() {
                            for (beta, vb) in v.iter().enumerate().take(right) {
                                *wa +=
                                    core.data()[alpha + left * (2 * tau + sigma + 4 * beta)] * vb;
                            }
                        }
                        next.push((s | (tau << j), t | (sigma << (n - 1 - j)), w));
                    }
                }
            }
            states = next;
        }
    }
    let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
    for (s, t, v) in states {
        dense[s + dim * t] = v[0];
    }
    dense
}

/// The normalized DFT `exp(2 pi i sign s t / N) / sqrt(N)`, column-major.
/// `s t` is reduced modulo `N` in integer arithmetic first, so each entry is
/// accurate to a few ulps.
fn dense_dft(n: usize, sign: f64) -> Vec<Complex64> {
    let dim = 1usize << n;
    let scale = 1.0 / (dim as f64).sqrt();
    let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
    for t in 0..dim {
        for s in 0..dim {
            let k = (s * t) % dim;
            let phase = 2.0 * std::f64::consts::PI * sign * k as f64 / dim as f64;
            dense[s + dim * t] = Complex64::new(phase.cos(), phase.sin()) * scale;
        }
    }
    dense
}

fn frobenius(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Largest singular value of a dense column-major square matrix.
fn spectral_norm(dim: usize, data: Vec<Complex64>) -> f64 {
    let rows = DynIndex::new_dyn(dim);
    let cols = DynIndex::new_dyn(dim);
    let tensor = IdxTensor::from_dense(vec![rows.clone(), cols], data).unwrap();
    let result = factorize(
        &tensor,
        std::slice::from_ref(&rows),
        &FactorizeOptions::svd().with_svd_policy(SvdTruncationPolicy::new(0.0)),
    )
    .unwrap();
    result
        .singular_values
        .unwrap()
        .into_iter()
        .fold(0.0, f64::max)
}

struct DenseCheck {
    eps: f64,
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
        eps: certificate.bound(r).unwrap().eps,
        observed: spectral_norm(1 << r, difference),
        observed_frobenius: frobenius(&ltr, &dft),
        contraction_spread: frobenius(&ltr, &rtl),
    }
}

/// Route A acceptance for #1777: the bound holds against the dense
/// `||A - F||_2` for every size up to `max_r`, and the ratio bound/observed is
/// printed so that a vacuous bound is visible.
fn assert_bound_holds_against_dense(options: FourierOptions, max_r: usize) {
    let certificate = FourierBoundCertificate::new(&options).unwrap();
    for r in 2..=max_r {
        let check = dense_check(r, &options, &certificate);
        eprintln!(
            "k={} sign={} R={r}: eps={:.3e} observed={:.3e} frobenius={:.3e} spread={:.1e} ratio={:.2e}",
            options.k,
            options.sign,
            check.eps,
            check.observed,
            check.observed_frobenius,
            check.contraction_spread,
            check.eps / check.observed,
        );
        // The Frobenius norm bounds the spectral norm from above, so this is
        // the stricter form of `observed <= eps`. Adding the contraction
        // spread charges the dense check's own rounding against the bound.
        assert!(
            check.observed_frobenius + check.contraction_spread <= check.eps,
            "R={r}: ||A - F||_F = {:.3e} (+ spread {:.1e}) exceeds eps = {:.3e}",
            check.observed_frobenius,
            check.contraction_spread,
            check.eps
        );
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
        assert!(bound.eps >= sqrt_n * delta);
        assert!(bound.eps <= sqrt_n * delta * (1.0 + 1e-8) + 1e-14);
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
