//! The random-probe residual check of the Fit contraction and of the sum fit:
//! `|⟨z, C⟩ - ⟨z, target⟩| / |⟨z, target⟩|`, maximised over the probes `z`.
//!
//! The probe orders a node's site legs by their index text, which holds the
//! random index id, so on an output with two or more site legs per node each
//! run draws other probes. Tests there bound the estimate by the one of the
//! unscaled network drawn in the same run; tests whose numbers must not depend
//! on the run use outputs with one site leg per node.

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_treetn::contraction::{contract, ContractionOptions};
use tensor4all_treetn::{
    contract_fit, contract_fit_from_initial, contract_fit_from_initial_on_session, fit_sum,
    fit_sum_with_report, fit_sum_with_report_on_session, FitOptions, FitResidualReport,
    ResidualCheck, TreeTN, TreeTNOperationError,
};

use crate::fit_from_initial_on_session::{chain, dense_distance, pair, with_session, Pair};

const CENTER: usize = 1;

/// A probe check of rank 2 with 4 samples and tolerance `tol`.
fn probe(tol: f64) -> ResidualCheck {
    ResidualCheck::random_probe(2, 4, 17, tol)
}

/// Fit options that truncate nothing but exact zeros.
fn untruncated(nfullsweeps: usize) -> FitOptions {
    FitOptions::new(nfullsweeps).with_svd_policy(SvdTruncationPolicy::new(1.0e-30))
}

/// `A B` on the Fit topology, exact up to rounding.
fn exact_product(
    a: &TreeTN<IdxTensor, usize>,
    b: &TreeTN<IdxTensor, usize>,
) -> TreeTN<IdxTensor, usize> {
    contract_fit(a, b, &CENTER, untruncated(2)).unwrap()
}

/// The report inside a failed check, or a panic naming the other error.
fn failed_report<T>(result: Result<T, TreeTNOperationError>) -> FitResidualReport {
    match result {
        Err(TreeTNOperationError::FitResidualCheckFailed { report, .. }) => report,
        Err(error) => panic!("expected a failed residual check, got {error}"),
        Ok(_) => panic!("expected a failed residual check, got a result"),
    }
}

fn assert_invalid_configuration<T>(result: Result<T, TreeTNOperationError>) {
    match result {
        Err(TreeTNOperationError::InvalidConfiguration { .. }) => {}
        Err(error) => panic!("expected an invalid configuration, got {error}"),
        Ok(_) => panic!("expected an invalid configuration, got a result"),
    }
}

/// Run `start` through a zero-sweep Fit, which returns it as given, under `check`.
fn check_start(
    pair: &Pair,
    start: &TreeTN<IdxTensor, usize>,
    check: ResidualCheck,
) -> Result<TreeTN<IdxTensor, usize>, TreeTNOperationError> {
    let options = FitOptions::new(0).with_residual_check(check);
    contract_fit_from_initial(&pair.a, &pair.b, &CENTER, options, start.clone())
}

/// The estimate of `start` against `A B`, read through a check with `tol = 0`,
/// which always fails.
fn estimate_of(pair: &Pair, start: &TreeTN<IdxTensor, usize>) -> f64 {
    failed_report(check_start(pair, start, probe(0.0))).estimate
}

/// Scaling `C = A B (1 + d)` by `factor` moves each ratio from `|d|` to
/// `|factor - 1 + factor d|`, so the estimate lies within `|factor| delta` of
/// `|factor - 1|`, with `delta` the estimate of the unscaled network.
fn assert_scaled_estimate(pair: &Pair, exact: &TreeTN<IdxTensor, usize>, factor: AnyScalar) {
    let delta = estimate_of(pair, exact);
    assert!(
        delta < 1.0e-10,
        "the exact product has estimate {delta:.3e}"
    );
    let shift = (factor.clone() - AnyScalar::new_real(1.0)).abs();
    let scaled = exact.scale(factor.clone()).unwrap();

    let report = failed_report(check_start(pair, &scaled, probe(shift / 2.0)));
    let bound = factor.abs() * delta + 4.0 * f64::EPSILON;
    assert!(
        (report.estimate - shift).abs() <= bound,
        "estimate {:.6e} for a shift of {shift:.6e}, bound {bound:.3e}",
        report.estimate
    );
    assert_eq!(report.tol, shift / 2.0);
    assert!(!report.passed);

    let kept = check_start(pair, &scaled, probe(2.0 * shift)).unwrap();
    assert_eq!(dense_distance(&kept, &scaled), 0.0);
}

#[test]
fn a_product_scaled_by_one_plus_eps_has_estimate_eps() {
    let pair = pair(3);
    let exact = exact_product(&pair.a, &pair.b);
    for eps in [1.0e-3, 0.25] {
        assert_scaled_estimate(&pair, &exact, AnyScalar::new_real(1.0 + eps));
    }
}

#[test]
fn the_zero_network_has_estimate_one() {
    let pair = pair(3);
    let zero = exact_product(&pair.a, &pair.b)
        .scale(AnyScalar::new_real(0.0))
        .unwrap();
    assert_eq!(estimate_of(&pair, &zero), 1.0);
}

#[test]
fn a_complex_product_is_checked_against_the_conjugated_probe() {
    let Pair { a, b, .. } = pair(3);
    let pair = Pair {
        a: a.scale(AnyScalar::new_complex(0.6, 0.8)).unwrap(),
        b: b.scale(AnyScalar::new_complex(0.3, -0.7)).unwrap(),
        out_a: Vec::new(),
        contracted: Vec::new(),
        out_b: Vec::new(),
    };
    // Both overlaps conjugate the probe; a mismatch would leave
    // 2 |Im ⟨z, A B⟩| / |⟨z, A B⟩| in the estimate of the exact product.
    let exact = exact_product(&pair.a, &pair.b);
    assert_scaled_estimate(&pair, &exact, AnyScalar::new_complex(1.0, 1.0e-3));
}

#[test]
fn a_node_without_site_indices_is_probed() {
    let out_a: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let contracted: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let out_b: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    // Node 1 carries no site index in either operand, so none in the output.
    let a_sites = vec![
        vec![out_a[0].clone(), contracted[0].clone()],
        Vec::new(),
        vec![out_a[1].clone(), contracted[1].clone()],
    ];
    let b_sites = vec![
        vec![contracted[0].clone(), out_b[0].clone()],
        Vec::new(),
        vec![contracted[1].clone(), out_b[1].clone()],
    ];
    let pair = Pair {
        a: chain(&a_sites, 2, 0),
        b: chain(&b_sites, 2, 11),
        out_a,
        contracted,
        out_b,
    };
    let exact = exact_product(&pair.a, &pair.b);
    assert_scaled_estimate(&pair, &exact, AnyScalar::new_real(1.01));
}

#[test]
fn the_check_never_changes_the_fitted_network() {
    let Pair { a, b, .. } = pair(3);
    assert!(!FitOptions::default().residual_check.is_enabled());
    assert!(!ContractionOptions::default().residual_check.is_enabled());

    let off = contract_fit(&a, &b, &CENTER, untruncated(2)).unwrap();
    let checked = contract_fit(
        &a,
        &b,
        &CENTER,
        untruncated(2).with_residual_check(probe(1.0e-6)),
    )
    .unwrap();
    assert_eq!(dense_distance(&checked, &off), 0.0);

    let options = ContractionOptions::fit().with_nfullsweeps(2);
    let off = contract(&a, &b, &CENTER, options.clone()).unwrap();
    let checked = contract(&a, &b, &CENTER, options.with_residual_check(probe(1.0))).unwrap();
    assert_eq!(dense_distance(&checked, &off), 0.0);
}

#[test]
fn contract_with_fit_returns_the_typed_error_on_a_failed_check() {
    let Pair { a, b, .. } = pair(3);
    let options = ContractionOptions::fit()
        .with_nfullsweeps(2)
        .with_max_bond_dim(1)
        .with_residual_check(probe(1.0e-12));
    let report = failed_report(contract(&a, &b, &CENTER, options));
    assert!(!report.passed);
    assert_eq!(report.tol, 1.0e-12);
}

/// Sites of one leg per node on `nodes` nodes.
fn single_leg_sites(nodes: usize) -> Vec<Vec<DynIndex>> {
    (0..nodes).map(|_| vec![DynIndex::new_dyn(2)]).collect()
}

#[test]
fn a_sum_start_scaled_by_one_plus_eps_has_estimate_eps() {
    let sites = single_leg_sites(3);
    let term = chain(&sites, 2, 0);
    for eps in [1.0e-3, 0.25] {
        let start = term.scale(AnyScalar::new_real(1.0 + eps)).unwrap();
        let options = FitOptions::new(0).with_residual_check(probe(eps / 2.0));
        let result =
            fit_sum_with_report(std::slice::from_ref(&term), &start, &CENTER, options).unwrap();
        let report = result.residual_check.expect("the check ran");
        // ⟨z, C⟩ and ⟨z, T⟩ differ only by the factor 1 + eps.
        assert!(
            (report.estimate - eps).abs() < 1.0e-12,
            "estimate {:.6e} for eps {eps:.3e}",
            report.estimate
        );
        assert!(!report.passed);
    }
}

/// Two terms on one-leg sites, and a start of bond dimension 4, enough for their sum.
fn sum_case(nodes: usize) -> (Vec<TreeTN<IdxTensor, usize>>, TreeTN<IdxTensor, usize>) {
    let sites = single_leg_sites(nodes);
    let terms = vec![chain(&sites, 2, 0), chain(&sites, 2, 5)];
    let start = chain(&sites, 4, 9);
    (terms, start)
}

#[test]
fn a_sum_fit_from_a_wrong_start_fails_with_zero_sweeps_and_passes_after_sweeps() {
    let (terms, start) = sum_case(3);

    // Report entries keep the network and report the failure.
    let zero_sweeps = FitOptions::new(0).with_residual_check(probe(1.0e-8));
    let result = fit_sum_with_report(&terms, &start, &CENTER, zero_sweeps.clone()).unwrap();
    let report = result.residual_check.expect("the check ran");
    assert!(!report.passed, "a random start passed with {report:?}");
    assert_eq!(dense_distance(&result.network, &start), 0.0);

    // The bare entry returns the same report as its error.
    let bare = failed_report(fit_sum(&terms, &start, &CENTER, zero_sweeps));
    assert_eq!(bare, report);

    let sweeps = untruncated(4).with_residual_check(probe(1.0e-8));
    let result = fit_sum_with_report(&terms, &start, &CENTER, sweeps.clone()).unwrap();
    let report = result.residual_check.expect("the check ran");
    assert!(report.passed, "four sweeps left {report:?}");
    fit_sum(&terms, &start, &CENTER, sweeps).unwrap();

    let off = fit_sum_with_report(&terms, &start, &CENTER, untruncated(4)).unwrap();
    assert!(off.residual_check.is_none());
    assert_eq!(dense_distance(&off.network, &result.network), 0.0);
}

#[test]
fn a_fit_cut_by_its_bond_cap_passes_above_its_error_and_fails_below() {
    // On four one-leg nodes the sum has rank 4 at the middle bond; a cap of 2 cuts it.
    let (terms, start) = sum_case(4);
    let exact = fit_sum(&terms, &start, &CENTER, untruncated(4))
        .unwrap()
        .to_dense()
        .unwrap();
    let capped_options = FitOptions::new(4).with_max_bond_dim(2);
    let capped = fit_sum(&terms, &start, &CENTER, capped_options.clone()).unwrap();
    let relative_error =
        capped.to_dense().unwrap().distance(&exact).unwrap() / exact.norm().unwrap();
    assert!(
        relative_error > 1.0e-4,
        "the cap must cut the sum, error {relative_error:.3e}"
    );

    // The estimate scatters around the relative error by a factor that
    // depends on the probes; these probes are fixed by the seed, and a factor
    // of 100 on either side separates the two cases.
    let above = capped_options
        .clone()
        .with_residual_check(probe(100.0 * relative_error));
    let passed = fit_sum_with_report(&terms, &start, &CENTER, above).unwrap();
    assert!(
        passed.residual_check.unwrap().passed,
        "{:?}",
        passed.residual_check
    );
    assert_eq!(dense_distance(&passed.network, &capped), 0.0);

    let below = capped_options.with_residual_check(probe(relative_error / 100.0));
    let failed = fit_sum_with_report(&terms, &start, &CENTER, below.clone()).unwrap();
    assert!(
        !failed.residual_check.unwrap().passed,
        "{:?}",
        failed.residual_check
    );
    assert_eq!(dense_distance(&failed.network, &capped), 0.0);
    failed_report(fit_sum(&terms, &start, &CENTER, below));
}

#[test]
fn global_and_session_routes_give_the_same_estimate() {
    let (terms, start) = sum_case(3);
    let options = FitOptions::new(0).with_residual_check(probe(1.0e-8));
    let global = fit_sum_with_report(&terms, &start, &CENTER, options.clone())
        .unwrap()
        .residual_check
        .unwrap();
    let on_session = with_session(|session| {
        fit_sum_with_report_on_session(&terms, &start, &CENTER, options, session)
            .unwrap()
            .residual_check
            .unwrap()
    });
    assert!(
        (global.estimate - on_session.estimate).abs() <= 1.0e-12 * global.estimate,
        "{global:?} vs {on_session:?}"
    );

    let pair = pair(3);
    let start = exact_product(&pair.a, &pair.b)
        .scale(AnyScalar::new_real(1.1))
        .unwrap();
    let options = FitOptions::new(0).with_residual_check(probe(1.0e-8));
    let global = failed_report(check_start(&pair, &start, probe(1.0e-8)));
    let on_session = failed_report(with_session(|session| {
        contract_fit_from_initial_on_session(&pair.a, &pair.b, &CENTER, options, start, session)
    }));
    assert!(
        (global.estimate - on_session.estimate).abs() <= 1.0e-12 * global.estimate,
        "{global:?} vs {on_session:?}"
    );
}

#[test]
fn a_check_the_fit_cannot_run_is_refused_before_any_tensor_work() {
    let pair = pair(3);
    let full = ResidualCheck::default();
    assert!(full.is_full());
    let zero_rank = ResidualCheck::random_probe(0, 4, 17, 1.0e-8);
    let negative_tol = ResidualCheck::random_probe(2, 4, 17, -1.0);

    for check in [full, zero_rank, negative_tol] {
        // An empty term list and a start without the output sites would be
        // refused later; the check is refused first.
        let options = FitOptions::new(1).with_residual_check(check.clone());
        let start = pair.a.clone();
        assert_invalid_configuration(fit_sum(&[], &start, &CENTER, options.clone()));
        assert_invalid_configuration(fit_sum_with_report(&[], &start, &CENTER, options.clone()));
        assert_invalid_configuration(contract_fit_from_initial(
            &pair.a,
            &pair.b,
            &CENTER,
            options.clone(),
            start,
        ));
        assert_invalid_configuration(contract_fit(&pair.a, &pair.b, &CENTER, options));
        assert_invalid_configuration(contract(
            &pair.a,
            &pair.b,
            &CENTER,
            ContractionOptions::fit().with_residual_check(check),
        ));
    }

    // Only Fit runs a check: another method refuses it rather than ignore it.
    let zipup = ContractionOptions::zipup().with_residual_check(probe(1.0e-8));
    assert!(zipup.validate().is_err());
    assert_invalid_configuration(contract(&pair.a, &pair.b, &CENTER, zipup));
}
