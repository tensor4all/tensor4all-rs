//! Policy-driven SVD compression and its truncation report (#1538).

use super::*;
use tensor4all_tensorbackend::{explicit::Session, CpuBackend};

/// Two cores whose two-site matrix is `diag(s)`, so the singular values of the
/// only bond are exactly `s`.
fn diag_train<T: TTScalar + Scalar>(s: &[f64]) -> SimpleTensorTrain<T> {
    let n = s.len();
    let zero = <T as Scalar>::from_f64(0.0);
    let a = Tensor3::from_fn([1, n, n], |[_, i, k]| {
        if i == k {
            <T as Scalar>::from_f64(1.0)
        } else {
            zero
        }
    })
    .unwrap();
    let b = Tensor3::from_fn([n, n, 1], |[k, j, _]| {
        if k == j {
            <T as Scalar>::from_f64(s[k])
        } else {
            zero
        }
    })
    .unwrap();
    SimpleTensorTrain::new(vec![a, b]).unwrap()
}

/// The three spectra of the #1538 reproduction, `δ = 0.1`, `σ_max = 1`.
const SPECTRA: [&[f64]; 3] = [
    &[1.0, 0.08, 0.08, 0.001],
    &[1.0, 0.09, 0.09, 0.09, 0.001],
    &[1.0, 0.05, 0.05, 0.05, 0.05, 0.001],
];

fn tail_norm(s: &[f64], rank: usize) -> f64 {
    s[rank..].iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn assert_report(report: &SvdTruncationReport, expected: f64, label: &str) {
    assert_eq!(report.discarded_norms.len(), 1, "{label}");
    for value in [report.discarded_norms[0], report.truncation_error] {
        assert!(
            (value - expected).abs() <= 1e-12 * expected,
            "{label}: reported {value:e}, expected {expected:e}"
        );
    }
}

fn diag_reproduction_generic<T>()
where
    T: TTScalar + Scalar + Default + Copy + BackendLinalgScalar + TensorScalar,
    f64: From<<T as TensorScalar>::Real>,
{
    let delta = 0.1;
    let per_value = SvdTruncationPolicy::new(delta);
    let tail = SvdTruncationPolicy::new(delta * delta)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    // (per-value rank, discarded-tail rank) from the issue's table.
    let ranks = [(1, 2), (1, 3), (1, 2)];
    for (s, (per_value_rank, tail_rank)) in SPECTRA.iter().zip(ranks) {
        for (policy, rank, name) in [
            (per_value, per_value_rank, "PerValue"),
            (tail, tail_rank, "DiscardedTailSum"),
        ] {
            let label = format!("{name} {s:?}");
            let mut tt = diag_train::<T>(s);
            let report = tt.compress_svd_with_policy(policy, None).unwrap();
            assert_eq!(tt.rank(), rank, "{label}");
            assert_report(&report, tail_norm(s, rank), &label);

            let mut backend = CpuBackend::with_threads(1).unwrap();
            let mut session = Session::new(backend.engine_mut());
            let mut on_session = diag_train::<T>(s);
            let session_report = on_session
                .compress_svd_with_policy_and_session(&mut session, policy, None)
                .unwrap();
            assert_eq!(on_session.rank(), rank, "{label} (session)");
            assert_report(&session_report, tail_norm(s, rank), &label);

            let original = diag_train::<T>(s);
            let (copy, copy_report) = original.compressed_svd_with_policy(policy, None).unwrap();
            assert_eq!(original.rank(), s.len(), "{label}: input unchanged");
            assert_eq!(copy.rank(), rank, "{label} (copy)");
            assert_report(&copy_report, tail_norm(s, rank), &label);
        }
    }
    // The discarded-tail rule keeps every per-bond error within δ.
    for s in SPECTRA {
        let mut tt = diag_train::<T>(s);
        let report = tt.compress_svd_with_policy(tail, None).unwrap();
        assert!(report.truncation_error <= delta, "{s:?}");
    }
}

#[test]
fn policy_compression_reproduces_issue_1538_f64() {
    diag_reproduction_generic::<f64>();
}

#[test]
fn policy_compression_reproduces_issue_1538_c64() {
    diag_reproduction_generic::<Complex64>();
}

#[test]
fn policy_compression_rank_cap_counts_capped_values_as_discarded() {
    let s = SPECTRA[1];
    let mut tt = diag_train::<f64>(s);
    let report = tt
        .compress_svd_with_policy(SvdTruncationPolicy::new(0.0).with_absolute(), Some(2))
        .unwrap();
    assert_eq!(tt.rank(), 2);
    assert_report(&report, tail_norm(s, 2), "cap 2");
}

/// Four sites of dimension 2 with bond dimension 4 and a fixed, decaying spectrum.
fn four_site_train() -> SimpleTensorTrain<f64> {
    let bond = 4;
    let entry = |a: usize, b: usize, c: usize, scale: f64| {
        let x = (a * 7 + b * 3 + c * 5 + 1) as f64;
        scale.powi((a + c) as i32) * (0.37 * x).sin()
    };
    let cores = vec![
        Tensor3::from_fn([1, 2, bond], |[a, b, c]| entry(a, b, c, 0.3)).unwrap(),
        Tensor3::from_fn([bond, 2, bond], |[a, b, c]| entry(a, b, c, 0.3)).unwrap(),
        Tensor3::from_fn([bond, 2, bond], |[a, b, c]| entry(a, b, c, 0.3)).unwrap(),
        Tensor3::from_fn([bond, 2, 1], |[a, b, c]| entry(a, b, c, 0.3)).unwrap(),
    ];
    SimpleTensorTrain::new(cores).unwrap()
}

fn dense(tt: &SimpleTensorTrain<f64>) -> Vec<f64> {
    (0..16)
        .map(|flat| {
            let index: Vec<usize> = (0..4).map(|site| (flat >> site) & 1).collect();
            tt.evaluate(&index).unwrap()
        })
        .collect()
}

#[test]
fn policy_compression_bounds_the_frobenius_error_under_a_budget() {
    let original = four_site_train();
    let reference = dense(&original);
    let norm = reference.iter().map(|x| x * x).sum::<f64>().sqrt();
    let per_bond = 0.05 * norm;
    let policy = SvdTruncationPolicy::new(per_bond * per_bond)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let (compressed, report) = original.compressed_svd_with_policy(policy, None).unwrap();

    assert_eq!(report.discarded_norms.len(), 3);
    assert!(report.truncation_error > 0.0, "the budget must truncate");
    assert!(compressed.rank() < original.rank());
    for (bond, &discarded) in report.discarded_norms.iter().enumerate() {
        assert!(
            discarded <= per_bond,
            "bond {bond}: {discarded:e} > {per_bond:e}"
        );
    }
    let total = report
        .discarded_norms
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    assert!((report.truncation_error - total).abs() <= 1e-15 * total);

    let error = dense(&compressed)
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    assert!(
        error <= report.truncation_error * (1.0 + 1e-10),
        "Frobenius error {error:e} exceeds the reported {:e}",
        report.truncation_error
    );
    assert!(error <= 3.0_f64.sqrt() * per_bond);
}

#[test]
fn policy_compression_rejects_invalid_options_before_mutation() {
    let original = diag_train::<f64>(SPECTRA[0]);
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    for (policy, cap) in [
        (SvdTruncationPolicy::new(f64::NAN), None),
        (SvdTruncationPolicy::new(-1.0), None),
        (SvdTruncationPolicy::new(0.1), Some(0)),
    ] {
        let mut tt = original.clone();
        assert!(matches!(
            tt.compress_svd_with_policy(policy, cap),
            Err(SimpleTensorTrainError::InvalidOperation { .. })
        ));
        assert!(matches!(
            tt.compress_svd_with_policy_and_session(&mut session, policy, cap),
            Err(SimpleTensorTrainError::InvalidOperation { .. })
        ));
        assert!(original.compressed_svd_with_policy(policy, cap).is_err());
        assert_eq!(tt.link_dims(), original.link_dims());
    }
}

#[test]
fn policy_compression_of_a_single_site_reports_no_bonds() {
    let mut tt = SimpleTensorTrain::<f64>::constant(&[3], 2.0);
    let report = tt
        .compress_svd_with_policy(SvdTruncationPolicy::new(0.1), None)
        .unwrap();
    assert!(report.discarded_norms.is_empty());
    assert_eq!(report.truncation_error, 0.0);
}

/// The scalar-tolerance path keeps its own rule (`σ >= tolerance · σ_max`):
/// per value, rank 1 on every #1538 spectrum, and it keeps a value that ties
/// the threshold, which the policy's strict per-value rule drops.
#[test]
fn scalar_tolerance_path_is_unchanged() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    for s in SPECTRA {
        let mut tt = diag_train::<f64>(s);
        tt.compress_svd_with_session(&mut session, 0.1, None)
            .unwrap();
        assert_eq!(tt.rank(), 1, "{s:?}");
        let mut tt = diag_train::<f64>(s);
        tt.compress(&CompressionOptions {
            method: CompressionMethod::SVD,
            tolerance: 0.1,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(tt.rank(), 1, "{s:?}");
    }

    let tie = [1.0, 0.5, 0.25];
    let mut old = diag_train::<f64>(&tie);
    old.compress_svd_with_session(&mut session, 0.5, None)
        .unwrap();
    assert_eq!(old.rank(), 2);
    let mut new = diag_train::<f64>(&tie);
    let report = new
        .compress_svd_with_policy(SvdTruncationPolicy::new(0.5), None)
        .unwrap();
    assert_eq!(new.rank(), 1);
    assert_report(&report, tail_norm(&tie, 1), "tie");

    // `normalize_error: false` keeps the absolute threshold on the old path.
    let mut absolute = diag_train::<f64>(&tie);
    absolute
        .compress(&CompressionOptions {
            method: CompressionMethod::SVD,
            tolerance: 0.25,
            normalize_error: false,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(absolute.rank(), 3);
}

/// Three sites whose two bonds truncate known spectra.
///
/// All site and bond dimensions are 3. Core 0 is `δ(i0, r)`, so its left
/// unfolding is the identity and the lossless pass leaves core 1 unchanged.
/// Core 1 is `a[l]·δ(i1, r) + b[l]·δ(i1, r+1 mod 3)` with `a ⟂ b` and
/// `‖a‖² + ‖b‖² = 1`, so its left unfolding has orthonormal columns: every
/// singular value is 1, the right singular vector matrix is the identity, and
/// the lossless pass leaves core 2 unchanged too. Core 2 is `t[k]·δ(i2, k)`.
///
/// The truncating pass therefore sees exactly `t` at bond 1, and at bond 0 an
/// orthogonal sum of an `‖a‖·‖t_kept‖` and an `‖b‖·‖t_kept‖` block, because `a`
/// and `b` are supported on different site indices `l`.
fn two_bond_train(a: &[f64], b: &[f64], t: &[f64]) -> SimpleTensorTrain<f64> {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(t.len(), n);
    let cores = vec![
        Tensor3::from_fn([1, n, n], |[_, i, k]| if i == k { 1.0 } else { 0.0 }).unwrap(),
        Tensor3::from_fn([n, n, n], |[l, s, r]| {
            let diagonal = if s == r { a[l] } else { 0.0 };
            let shifted = if s == (r + 1) % n { b[l] } else { 0.0 };
            diagonal + shifted
        })
        .unwrap(),
        Tensor3::from_fn([n, n, 1], |[k, j, _]| if k == j { t[k] } else { 0.0 }).unwrap(),
    ];
    SimpleTensorTrain::new(cores).unwrap()
}

/// `discarded_norms` is indexed by bond, not by the (reverse) order in which the
/// truncating sweep visits the bonds. Both values are analytic and far above
/// rounding: bond 0 discards `‖b‖·‖t_kept‖ = 0.0559…` and bond 1 `t[2] = 1e-6`,
/// a factor 5.6·10⁴ apart, so a reversed or rotated vector fails on both entries.
#[test]
fn discarded_norms_are_indexed_by_bond() {
    let norm_b: f64 = 0.05;
    let a = [(1.0 - norm_b * norm_b).sqrt(), 0.0, 0.0];
    let b = [0.0, norm_b, 0.0];
    // Per-value relative 0.1: bond 1 keeps `1, 0.5` and drops `1e-6`; bond 0 then
    // keeps the `‖a‖` block and drops the `‖b‖` one.
    let t = [1.0, 0.5, 1e-6];
    let mut tt = two_bond_train(&a, &b, &t);
    let report = tt
        .compress_svd_with_policy(SvdTruncationPolicy::new(0.1), None)
        .unwrap();

    assert_eq!(tt.link_dims(), vec![1, 2]);
    assert_eq!(report.discarded_norms.len(), 2);

    let norm_t_kept = (t[0] * t[0] + t[1] * t[1]).sqrt();
    let expected_bond_0 = norm_b * norm_t_kept;
    let expected_bond_1 = t[2];
    assert!(
        (report.discarded_norms[0] - expected_bond_0).abs() <= 1e-12 * expected_bond_0,
        "bond 0: reported {:e}, expected {expected_bond_0:e}",
        report.discarded_norms[0]
    );
    assert!(
        (report.discarded_norms[1] - expected_bond_1).abs() <= 1e-12 * expected_bond_1,
        "bond 1: reported {:e}, expected {expected_bond_1:e}",
        report.discarded_norms[1]
    );
    let total = (expected_bond_0 * expected_bond_0 + expected_bond_1 * expected_bond_1).sqrt();
    assert!((report.truncation_error - total).abs() <= 1e-12 * total);
}

/// A bond that keeps every singular value reports an exact `0.0` at its own
/// index, while the other bond still reports its discarded norm at the other.
#[test]
fn a_bond_that_discards_nothing_reports_zero_at_its_index() {
    let norm_b: f64 = 0.05;
    let a = [(1.0 - norm_b * norm_b).sqrt(), 0.0, 0.0];
    let b = [0.0, norm_b, 0.0];
    // Every ratio is above 0.1, so bond 1 keeps all three values; bond 0 then
    // keeps the `‖a‖` block and drops the `‖b‖` one.
    let t = [1.0, 0.5, 0.4];
    let mut tt = two_bond_train(&a, &b, &t);
    let report = tt
        .compress_svd_with_policy(SvdTruncationPolicy::new(0.1), None)
        .unwrap();

    assert_eq!(tt.link_dims(), vec![1, 3]);
    assert_eq!(report.discarded_norms.len(), 2);
    assert_eq!(
        report.discarded_norms[1], 0.0,
        "bond 1 keeps every singular value, so it must report an exact zero"
    );
    let norm_t = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let expected_bond_0 = norm_b * norm_t;
    assert!(
        (report.discarded_norms[0] - expected_bond_0).abs() <= 1e-12 * expected_bond_0,
        "bond 0: reported {:e}, expected {expected_bond_0:e}",
        report.discarded_norms[0]
    );
    assert!((report.truncation_error - expected_bond_0).abs() <= 1e-12 * expected_bond_0);
}
