//! The report of `TreeTN::compress_chain_with_report_on_session`: known cuts,
//! both sweep directions, real and complex chains, and agreement with
//! `compress_chain_on_session` (#1937).

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::{ColMajorArray, DiscardedNorm, DynIndex, IdxTensor, TensorElement};
use tensor4all_tensorbackend::{explicit::Session, CpuBackend, StorageScalar};
use tensor4all_treetn::{CanonicalForm, CanonicalizationOptions, TreeTN, TruncationReport};

fn on_session<R>(body: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    body(&mut session)
}

fn hypot_all(values: &[f64]) -> f64 {
    values.iter().rev().copied().fold(0.0, f64::hypot)
}

fn rss(report: &TruncationReport<usize>) -> f64 {
    report
        .steps
        .iter()
        .rev()
        .map(|step| step.discarded_norm.total)
        .fold(0.0, f64::hypot)
}

fn distance(a: &TreeTN<IdxTensor, usize>, b: &TreeTN<IdxTensor, usize>) -> f64 {
    a.contract_to_tensor()
        .unwrap()
        .sub(&b.contract_to_tensor().unwrap())
        .unwrap()
        .norm()
        .unwrap()
}

trait ScalarSample: TensorElement + StorageScalar {
    fn from_real_phase(value: f64, step: usize) -> Self;
    fn random(rng: &mut ChaCha8Rng) -> Self;
    fn raw_bits(self) -> Vec<u64>;
}

impl ScalarSample for f64 {
    fn from_real_phase(value: f64, _step: usize) -> Self {
        value
    }

    fn random(rng: &mut ChaCha8Rng) -> Self {
        rng.random_range(-1.0..1.0)
    }

    fn raw_bits(self) -> Vec<u64> {
        vec![self.to_bits()]
    }
}

impl ScalarSample for Complex64 {
    fn from_real_phase(value: f64, step: usize) -> Self {
        let angle = 0.7 * step as f64;
        Complex64::from_polar(value, angle)
    }

    fn random(rng: &mut ChaCha8Rng) -> Self {
        Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))
    }

    fn raw_bits(self) -> Vec<u64> {
        vec![self.re.to_bits(), self.im.to_bits()]
    }
}

/// Two-site chain representing `diag(weights)` with optional per-entry phases.
fn diagonal_two_site<T: ScalarSample>(
    weights: &[f64],
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let dim = weights.len();
    let mut left = vec![T::zero(); dim * dim];
    let mut right = vec![T::zero(); dim * dim];
    for (i, &w) in weights.iter().enumerate() {
        left[i + dim * i] = T::from_real_phase(1.0, i);
        right[i + dim * i] = T::from_real_phase(w, i + 3);
    }
    let cores = vec![
        ColMajorArray::new(left, vec![1, dim, dim]).unwrap(),
        ColMajorArray::new(right, vec![dim, dim, 1]).unwrap(),
    ];
    TreeTN::from_chain_cores(cores).unwrap()
}

fn random_chain<T: ScalarSample>(
    length: usize,
    site_dim: usize,
    bond_dim: usize,
    seed: u64,
) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cores = (0..length)
        .map(|pos| {
            let left = if pos == 0 { 1 } else { bond_dim };
            let right = if pos + 1 == length { 1 } else { bond_dim };
            let data = (0..left * site_dim * right)
                .map(|_| T::random(&mut rng))
                .collect();
            ColMajorArray::new(data, vec![left, site_dim, right]).unwrap()
        })
        .collect();
    TreeTN::from_chain_cores(cores).unwrap()
}

fn assert_cores_bit_identical<T: ScalarSample>(
    expected: &TreeTN<IdxTensor, usize>,
    actual: &TreeTN<IdxTensor, usize>,
    sites: &[DynIndex],
) {
    let exp_cores = expected.chain_cores::<T>(sites).unwrap();
    let act_cores = actual.chain_cores::<T>(sites).unwrap();
    assert_eq!(exp_cores.len(), act_cores.len());
    for (pos, (want, got)) in exp_cores.iter().zip(&act_cores).enumerate() {
        assert_eq!(want.shape(), got.shape(), "core {pos} shape");
        let want_bits: Vec<_> = want.data().iter().flat_map(|v| v.raw_bits()).collect();
        let got_bits: Vec<_> = got.data().iter().flat_map(|v| v.raw_bits()).collect();
        assert_eq!(want_bits, got_bits, "core {pos} bits");
    }
    assert_eq!(expected.canonical_form(), actual.canonical_form());
    assert_eq!(expected.canonical_region(), actual.canonical_region());
}

fn known_cuts_generic<T: ScalarSample>() {
    let weights = [1.0, 0.5, 0.25, 1e-6];
    let exact_norm = hypot_all(&weights);
    let (chain, sites) = diagonal_two_site::<T>(&weights);

    let cases = [
        ("none", 0.0, None, 0.0, 0.0),
        ("tolerance only", 1e-3, None, 1e-6, 0.0),
        (
            "cap only",
            0.0,
            Some(2),
            hypot_all(&[0.25, 1e-6]),
            hypot_all(&[0.25, 1e-6]),
        ),
        ("both", 1e-3, Some(2), hypot_all(&[0.25, 1e-6]), 0.25),
        ("cap equals full rank", 0.0, Some(4), 0.0, 0.0),
    ];

    for (label, tolerance, cap, want_total, want_cap) in cases {
        let (compressed, report, plain) = on_session(|session| {
            let (c, r) = chain
                .clone()
                .compress_chain_with_report_on_session(tolerance, cap, session)
                .unwrap();
            let p = chain
                .clone()
                .compress_chain_on_session(tolerance, cap, session)
                .unwrap();
            (c, r, p)
        });
        assert_cores_bit_identical::<T>(&plain, &compressed, &sites);
        assert_eq!(report.steps.len(), 1, "{label}");
        assert_eq!(report.steps[0].region, [1, 0], "{label}");
        let input_norm = report.input_norm.expect("input_norm present");
        assert!(
            (input_norm - exact_norm).abs() < 1e-13 * exact_norm,
            "{label}: input_norm {input_norm} vs {exact_norm}"
        );
        let bound = report.error_bound();
        assert!(
            (bound.total - want_total).abs() < 1e-13,
            "{label}: total {} vs {want_total}",
            bound.total
        );
        assert!(
            (bound.by_max_bond_dim - want_cap).abs() < 1e-13,
            "{label}: by_max_bond_dim {} vs {want_cap}",
            bound.by_max_bond_dim
        );
        let rel = report.relative_error_bound();
        assert!(
            (rel.total - want_total / exact_norm).abs() < 1e-13,
            "{label}: relative total"
        );
        assert!(
            (rel.by_max_bond_dim - want_cap / exact_norm).abs() < 1e-13,
            "{label}: relative cap"
        );
        let dist = distance(&chain, &compressed);
        assert!(
            (dist - want_total).abs() < 1e-13,
            "{label}: dense distance {dist} vs {want_total}"
        );
    }

    // Rank-1 product state on bond dim 2: with a tolerance above round-off and
    // cap 1, the bond sits at the cap and the cap's share is zero.
    let (rank1, _) = diagonal_two_site::<T>(&[3.0, 0.0]);
    let (compressed, report) = on_session(|session| {
        rank1
            .clone()
            .compress_chain_with_report_on_session(1e-12, Some(1), session)
            .unwrap()
    });
    assert_eq!(compressed.link_dims(), vec![1]);
    assert_eq!(report.error_bound().by_max_bond_dim, 0.0);
    assert!(report.error_bound().total < 1e-14);
}

#[test]
fn known_cuts_f64() {
    known_cuts_generic::<f64>();
}

#[test]
fn known_cuts_c64() {
    known_cuts_generic::<Complex64>();
}

fn random_chains_both_directions_generic<T: ScalarSample>() {
    for seed in [7_u64, 19, 1015] {
        let (chain, sites) = random_chain::<T>(5, 3, 5, seed);
        let exact_norm = chain.contract_to_tensor().unwrap().norm().unwrap();
        let centered = chain
            .clone()
            .canonicalize(
                [0],
                CanonicalizationOptions::default().with_form(CanonicalForm::Unitary),
            )
            .unwrap();

        for (direction, input, expected_regions, expected_center) in [
            ("backward", &chain, vec![[4, 3], [3, 2], [2, 1], [1, 0]], 0),
            (
                "forward",
                &centered,
                vec![[0, 1], [1, 2], [2, 3], [3, 4]],
                4,
            ),
        ] {
            for (tolerance, cap) in [(0.0, None), (1e-2, None), (0.0, Some(2)), (1e-1, Some(3))] {
                let (compressed, report, plain) = on_session(|session| {
                    let (c, r) = input
                        .clone()
                        .compress_chain_with_report_on_session(tolerance, cap, session)
                        .unwrap();
                    let p = input
                        .clone()
                        .compress_chain_on_session(tolerance, cap, session)
                        .unwrap();
                    (c, r, p)
                });
                assert_cores_bit_identical::<T>(&plain, &compressed, &sites);
                assert_eq!(compressed.canonical_region(), &[expected_center].into());
                let regions: Vec<_> = report.steps.iter().map(|s| s.region).collect();
                assert_eq!(regions, expected_regions, "seed {seed} {direction}");
                let input_norm = report.input_norm.expect("input_norm");
                assert!(
                    (input_norm - exact_norm).abs() < 1e-11 * exact_norm,
                    "seed {seed} {direction}: norm {input_norm} vs {exact_norm}"
                );
                let dist = distance(input, &compressed);
                let bound = report.error_bound().total;
                let step_rss = rss(&report);
                assert!(
                    dist <= bound + 1e-12 * exact_norm,
                    "seed {seed} {direction} tol={tolerance} cap={cap:?}: dist {dist:e} > bound {bound:e}"
                );
                // One-directional sweep projectors are nested, so RSS is also a bound.
                assert!(
                    dist <= step_rss + 1e-12 * exact_norm,
                    "seed {seed} {direction} tol={tolerance} cap={cap:?}: dist {dist:e} > rss {step_rss:e}"
                );
                assert!(
                    report.error_bound().by_max_bond_dim <= bound + 1e-15 * exact_norm,
                    "cap share exceeds total"
                );
            }
        }
    }
}

#[test]
fn random_chains_both_directions_f64() {
    random_chains_both_directions_generic::<f64>();
}

#[test]
fn random_chains_both_directions_c64() {
    random_chains_both_directions_generic::<Complex64>();
}

#[test]
fn tiny_and_zero_norm_chains_stay_finite() {
    let (tiny, _) = diagonal_two_site::<f64>(&[4e-170, 3e-170]);
    let (_, report) = on_session(|session| {
        tiny.compress_chain_with_report_on_session(0.0, Some(1), session)
            .unwrap()
    });
    let input_norm = report.input_norm.unwrap();
    assert!((input_norm - 5e-170).abs() < 1e-183);
    let rel = report.relative_error_bound();
    assert!(rel.total.is_finite() && (rel.total - 0.6).abs() < 1e-13);
    assert!(rel.by_max_bond_dim.is_finite() && (rel.by_max_bond_dim - 0.6).abs() < 1e-13);

    let (zero, _) = diagonal_two_site::<f64>(&[0.0, 0.0]);
    let (_, report) = on_session(|session| {
        zero.compress_chain_with_report_on_session(0.0, Some(1), session)
            .unwrap()
    });
    assert_eq!(report.input_norm, Some(0.0));
    assert_eq!(report.error_bound(), DiscardedNorm::default());
    assert_eq!(report.relative_error_bound(), DiscardedNorm::default());
}

#[test]
fn empty_and_single_node_chains_report_no_steps() {
    let (empty, _) = TreeTN::from_chain_cores::<f64>(vec![]).unwrap();
    let (compressed, report) = on_session(|session| {
        empty
            .compress_chain_with_report_on_session(0.1, Some(1), session)
            .unwrap()
    });
    assert_eq!(compressed.node_count(), 0);
    assert!(report.steps.is_empty());
    assert_eq!(report.input_norm, None);
    assert_eq!(report.error_bound(), DiscardedNorm::default());
    assert_eq!(report.relative_error_bound(), DiscardedNorm::default());

    let core = ColMajorArray::new(vec![2.0_f64, 3.0], vec![1, 2, 1]).unwrap();
    let (single, _) = TreeTN::from_chain_cores(vec![core]).unwrap();
    let (compressed, report) = on_session(|session| {
        single
            .compress_chain_with_report_on_session(0.1, Some(1), session)
            .unwrap()
    });
    assert_eq!(compressed.node_count(), 1);
    assert!(report.steps.is_empty());
    assert_eq!(report.input_norm, None);
    assert_eq!(report.error_bound(), DiscardedNorm::default());
    assert_eq!(report.relative_error_bound(), DiscardedNorm::default());
}

#[test]
fn invalid_options_return_errors() {
    let (chain, _) = diagonal_two_site::<f64>(&[2.0, 1.0]);
    for (tolerance, cap) in [(-0.1, None), (f64::NAN, None), (0.0, Some(0))] {
        let result = on_session(|session| {
            chain
                .clone()
                .compress_chain_with_report_on_session(tolerance, cap, session)
        });
        assert!(result.is_err(), "expected error for ({tolerance}, {cap:?})");
    }
}
