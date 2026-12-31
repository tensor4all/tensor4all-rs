use super::*;
use crate::fourier::dense_reference::{dense_dft, dense_operator, frobenius, spectral_norm};
use crate::fourier::error_bound::same_bits;
use crate::fourier::{fourier_cores, fourier_cores_with, uncompressed_fourier_cores};
use tensor4all_tensorbackend::CpuBackend;

struct DenseCheck {
    bound: CompressedFourierErrorBound,
    /// `||A_c - F||_2` from a dense SVD.
    observed: f64,
    /// `||A_c - F||_F`, an upper bound on `observed`.
    observed_frobenius: f64,
    /// `||A_c - A_u||_2`: what compression actually changed.
    compression_change: f64,
    /// Spread between the two dense contraction orders of `A_c`.
    contraction_spread: f64,
}

fn dense_check(r: usize, options: &FourierOptions) -> DenseCheck {
    let certified = certified_fourier_cores(r, options).unwrap();
    let compressed = dense_operator(&certified.cores, true);
    let spread = frobenius(&compressed, &dense_operator(&certified.cores, false));
    let uncompressed = dense_operator(&uncompressed_fourier_cores(r, options).unwrap(), true);
    let dft = dense_dft(r, options.sign);
    let dim = 1 << r;
    let to_dft: Vec<_> = compressed.iter().zip(&dft).map(|(a, f)| a - f).collect();
    let to_uncompressed: Vec<_> = compressed
        .iter()
        .zip(&uncompressed)
        .map(|(a, u)| a - u)
        .collect();
    DenseCheck {
        bound: certified.bound,
        observed: spectral_norm(dim, to_dft),
        observed_frobenius: frobenius(&compressed, &dft),
        compression_change: spectral_norm(dim, to_uncompressed),
        contraction_spread: spread,
    }
}

/// Route B acceptance for #1777: the bound for the compressed operator holds
/// against the dense `||A_c - F||_2`, and the ratios are printed.
fn assert_compressed_bound_holds(options: FourierOptions, max_r: usize) {
    for r in 2..=max_r {
        let check = dense_check(r, &options);
        let bound = &check.bound;
        eprintln!(
            "k={} sign={} tol={:e} cap={:?} R={r}: eps={:.3e} (A {:.3e}, sweeps {:.3e}, norm {:.1e}) \
             observed={:.3e} ratio={:.2e} | compression change={:.3e} sweeps/change={:.2e}",
            options.k,
            options.sign,
            options.tolerance,
            options.max_bond_dim,
            bound.eps,
            bound.interpolant.eps,
            bound.sweeps,
            bound.normalization,
            check.observed,
            bound.eps / check.observed,
            check.compression_change,
            bound.sweeps / check.compression_change.max(f64::MIN_POSITIVE),
        );
        assert!(
            check.observed_frobenius + check.contraction_spread <= bound.eps,
            "R={r}: ||A_c - F||_F = {:.3e} (+ spread {:.1e}) exceeds eps = {:.3e}",
            check.observed_frobenius,
            check.contraction_spread,
            bound.eps
        );
        assert!(check.observed <= check.observed_frobenius * (1.0 + 1e-12));
        // The sweep term alone must cover what compression changed.
        assert!(
            check.compression_change
                <= bound.sweeps + bound.normalization + check.contraction_spread,
            "R={r}: compression changed the operator by {:.3e}, sweep bound {:.3e}",
            check.compression_change,
            bound.sweeps
        );
    }
}

#[test]
fn compressed_bound_holds_against_dense_dft_default_options() {
    assert_compressed_bound_holds(FourierOptions::forward(), 8);
}

#[test]
fn compressed_bound_holds_against_dense_dft_inverse_sign() {
    assert_compressed_bound_holds(FourierOptions::inverse(), 7);
}

#[test]
fn compressed_bound_holds_with_a_looser_pivot_tolerance() {
    let options = FourierOptions {
        tolerance: 1e-6,
        ..FourierOptions::forward()
    };
    assert_compressed_bound_holds(options, 7);
}

#[test]
fn compressed_bound_holds_under_a_hard_rank_cap() {
    // A cap far below the needed rank makes the operator inaccurate; the bound
    // must still hold and report it.
    let options = FourierOptions {
        max_bond_dim: Some(4),
        ..FourierOptions::forward()
    };
    assert_compressed_bound_holds(options.clone(), 7);
    let bound = certified_fourier_cores(7, &options).unwrap().bound;
    assert!(bound.eps > 1e-6, "eps = {:.3e}", bound.eps);
}

#[test]
fn certified_cores_are_the_production_cores() {
    for options in [FourierOptions::forward(), FourierOptions::inverse()] {
        for r in [2, 3, 6, 12] {
            let certified = certified_fourier_cores(r, &options).unwrap();
            let production = fourier_cores(r, &options).unwrap();
            assert_eq!(certified.cores.len(), production.len());
            assert!(certified
                .cores
                .iter()
                .zip(&production)
                .all(|(a, b)| same_bits(a, b)));
        }
    }
}

#[test]
fn certified_session_cores_are_the_session_production_cores() {
    let options = FourierOptions::forward();
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let certified = certified_fourier_cores_on_session(10, &options, &mut session).unwrap();
    let production = fourier_cores_with(10, &options, Some(&mut session)).unwrap();
    assert_eq!(certified.cores.len(), production.len());
    assert!(certified
        .cores
        .iter()
        .zip(&production)
        .all(|(a, b)| same_bits(a, b)));
    let global = certified_fourier_cores(10, &options).unwrap();
    assert!(certified.bound.eps.is_finite());
    if certified.cores == global.cores {
        assert_eq!(certified.bound, global.bound);
    }
}

#[test]
fn compressed_bound_rejects_unnormalized_options() {
    let options = FourierOptions {
        normalize: false,
        ..FourierOptions::forward()
    };
    assert!(matches!(
        certified_fourier_cores(4, &options),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
}

#[test]
fn gram_diagonals_match_dense_frobenius_norms() {
    // Prefix Gram diagonals are squared Frobenius norms of the open-bond
    // prefix operators; check them against a direct sum of squares.
    let options = FourierOptions::forward();
    let cores = fourier_cores(5, &options).unwrap();
    let prefix = left_gram_diagonals(&cores[..3]);
    let suffix = right_gram_diagonals(&cores);
    // Brute force ||Pre_a||_F^2 for the three-core prefix.
    let bond = cores[2].shape()[2];
    let mut brute = vec![0.0; bond];
    for p0 in 0..4 {
        for p1 in 0..4 {
            for p2 in 0..4 {
                for (a, slot) in brute.iter_mut().enumerate() {
                    let mut value = Complex64::new(0.0, 0.0);
                    for x in 0..cores[0].shape()[2] {
                        for y in 0..cores[1].shape()[2] {
                            value += entry(&cores[0], 0, p0, x)
                                * entry(&cores[1], x, p1, y)
                                * entry(&cores[2], y, p2, a);
                        }
                    }
                    *slot += value.norm_sqr();
                }
            }
        }
    }
    for (bound, exact) in prefix[3].iter().zip(&brute) {
        assert!(*bound >= *exact);
        assert!(*bound <= exact * (1.0 + 1e-10) + 1e-300);
    }
    // Whole-chain environments are the squared Frobenius norm of the operator,
    // which for the normalized DFT on 2^5 points is 2^5.
    assert!((prefix.len(), suffix.len()) == (4, 6));
    assert!((suffix[0][0] - 32.0).abs() < 1e-9);
}

mod heavy_dense {
    use super::*;

    /// The compressed operator bound against the dense DFT at R = 9 for both
    /// signs (#1777); the default suite covers forward through R = 8 and
    /// inverse through R = 7.
    #[test]
    #[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
    fn heavy_compressed_bound_holds_against_dense_dft_up_to_r9() {
        for options in [FourierOptions::forward(), FourierOptions::inverse()] {
            assert_compressed_bound_holds(options, 9);
        }
    }

    #[test]
    #[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
    fn compressed_bound_stays_informative_at_large_sizes() {
        // Regression guard on usefulness (#1798), not on correctness. With the
        // default options the compressed MPO (bond 13-14) is certified within a
        // few times the uncompressed route A bound, and the whole bound grows
        // like sqrt(N): the Loewner Gram enclosure no longer loses 2.4x per site
        // (see the design note's "Range of usefulness").
        let mut previous: Option<f64> = None;
        for r in [12, 20, 30, 40, 50] {
            let bound = certified_fourier_cores(r, &FourierOptions::forward())
                .unwrap()
                .bound;
            eprintln!(
                "k=25 R={r}: eps={:.3e} A={:.3e} sweeps={:.3e} normalization={:.3e}",
                bound.eps, bound.interpolant.eps, bound.sweeps, bound.normalization
            );
            assert!(bound.sweeps + bound.normalization < 10.0 * bound.interpolant.eps);
            assert!(bound.defect() >= 2.0 * bound.eps);
            if let Some(previous) = previous {
                // At most about sqrt(2) per bit, with room for the drift.
                let bits = if r == 20 { 8 } else { 10 };
                assert!(bound.eps < previous * 1.6_f64.powi(bits), "R={r}");
            }
            previous = Some(bound.eps);
        }
        let r50_eps = previous.expect("the loop checked R = 50");
        assert!(r50_eps < 1e-3, "R=50 eps = {:.3e}", r50_eps);
    }
}

#[test]
fn compensated_dot_product_encloses_cancellation() {
    // 1e16 + 1 - 1e16 loses the 1 in plain summation; Dot2 keeps it.
    let (value, error) = dot2(&[(1e16, 1.0), (1.0, 1.0), (-1e16, 1.0)]);
    assert_eq!(value, 1.0);
    // u |value| + gamma_3^2 (2e16 + 1) is about 2.3e-15.
    assert!(error < 1e-14);
    let (value, error) = dot2(&[(0.1, 0.3), (0.2, -0.15)]);
    let exact = 0.1 * 0.3 - 0.2 * 0.15;
    assert!((value - exact).abs() <= error + 1e-17);
}

#[test]
fn axis_product_bound_keeps_the_two_values_apart() {
    let eps = [1e-10, 3e-10, 2e-11];
    let (defect, approximation) = fourier_axis_product_bound(&eps);
    // The defect is the largest factor's eta, not a sum or product over axes.
    let eta = 2.0 * 3e-10 + 3e-10 * 3e-10;
    assert!(defect >= eta && defect <= eta * (1.0 + 1e-8));
    // The approximation error is prod (1 + eps) - 1 ≈ sum eps, rounded up.
    let product = eps.iter().fold(1.0, |p, e| p * (1.0 + e)) - 1.0;
    assert!(approximation >= product);
    assert!(approximation <= product + 1e-14);
    // One axis: eta = 2 eps + eps^2 and approximation = eps, both rounded up.
    let (defect, approximation) = fourier_axis_product_bound(&[0.5]);
    assert!((1.25..1.25 * (1.0 + 1e-8)).contains(&defect));
    assert!((0.5..0.5 * (1.0 + 1e-8)).contains(&approximation));
    assert_eq!(fourier_axis_product_bound(&[]), (0.0, 0.0));
}
