//! The report of a truncation: what every step discarded, the share of the bond
//! cap, and the bound on the error (#1937).

use std::fmt::Debug;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tenferro_cpu::CpuEngine;
use tensor4all_core::{
    tensor::RandomScalar, DiscardedNorm, DynIndex, IdxTensor, SvdTruncationPolicy, TensorElement,
};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{TreeTN, TruncationOptions, TruncationReport};

use crate::{
    src_error_check::{fixed_indices, network},
    src_stopping::Network,
};

fn options(cutoff: f64, max_bond_dim: Option<usize>) -> TruncationOptions {
    let options = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(cutoff));
    match max_bond_dim {
        Some(cap) => options.with_max_bond_dim(cap),
        None => options,
    }
}

/// Run `body` on a session of its own; no session is open outside of it, so the
/// checks around it may use the process-global engine.
fn on_session<R>(body: impl FnOnce(&mut Session<'_>) -> R) -> R {
    let mut engine = CpuEngine::serial();
    let mut session = Session::new(&mut engine);
    body(&mut session)
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn distance(left: &Network, right: &Network) -> f64 {
    let difference = left.to_dense().unwrap().sub(&right.to_dense().unwrap());
    difference.unwrap().norm().unwrap()
}

/// The root of the summed squares of the step losses.
fn root_sum_of_squares(report: &TruncationReport<usize>) -> f64 {
    let losses: Vec<_> = report
        .steps
        .iter()
        .map(|s| s.discarded_norm.total)
        .collect();
    norm(&losses)
}

/// A star around node 0 in which branch `b` is the matrix `Σ_i w_b[i] |i⟩⟨i|`
/// between a site of the hub and the leaf `b + 1`. Two branches make a chain:
///
/// ```text
///   leaf 1 ── hub 0 ── leaf 2
///               │
///             leaf 3
/// ```
///
/// Across the edge to leaf `b + 1` the network has the singular values `w_b`
/// times the norms of the other branches. `scalar(value, k)` may add a phase.
fn star<T: TensorElement>(weights: &[Vec<f64>], scalar: fn(f64, usize) -> T) -> Network {
    let mut hub_indices = Vec::new();
    let mut leaves = Vec::new();
    for branch in weights {
        let dim = branch.len();
        let [hub_site, bond, leaf_site] = [dim; 3].map(DynIndex::new_dyn);
        hub_indices.extend([hub_site, bond.clone()]);
        let identity = (0..dim * dim)
            .map(|k| scalar(if k % (dim + 1) == 0 { 1.0 } else { 0.0 }, 0))
            .collect();
        leaves.push(IdxTensor::from_dense(vec![bond, leaf_site], identity).unwrap());
    }
    let size: usize = weights.iter().map(|branch| branch.len().pow(2)).product();
    let hub = (0..size)
        .map(|flat| {
            let (mut rest, mut value, mut phase) = (flat, 1.0, 0);
            for branch in weights {
                let dim = branch.len();
                let (row, column) = (rest % dim, rest / dim % dim);
                rest /= dim * dim;
                value *= if row == column { branch[row] } else { 0.0 };
                phase += row;
            }
            scalar(value, phase)
        })
        .collect();
    let mut tensors = vec![IdxTensor::from_dense(hub_indices, hub).unwrap()];
    tensors.extend(leaves);
    TreeTN::from_tensors(tensors, (0..=weights.len()).collect()).unwrap()
}

/// Every step must report the tail of its branch, times the norm that the other
/// branches have at that step.
fn assert_steps_are_the_known_tails(
    report: &TruncationReport<usize>,
    weights: &[Vec<f64>],
    cutoff: f64,
    max_bond_dim: Option<usize>,
    label: &str,
) {
    assert_eq!(report.steps.len(), 2 * weights.len(), "{label}");
    let mut kept = weights.to_vec();
    let input_norm: f64 = kept.iter().map(|branch| norm(branch)).product();
    assert!(
        (report.input_norm.unwrap() - input_norm).abs() < 1e-13,
        "{label}: input norm {:?}, expected {input_norm}",
        report.input_norm
    );
    for step in &report.steps {
        let branch = step.region[0].max(step.region[1]) - 1;
        let others: f64 = (0..kept.len())
            .filter(|&other| other != branch)
            .map(|other| norm(&kept[other]))
            .product();
        let values = &mut kept[branch];
        let threshold = cutoff * values[0];
        let policy_rank = values.iter().filter(|&&value| value > threshold).count();
        let rank = max_bond_dim.map_or(policy_rank, |cap| policy_rank.min(cap));
        let expected = DiscardedNorm {
            total: others * norm(&values[rank..]),
            by_max_bond_dim: others * norm(&values[rank..policy_rank]),
        };
        let actual = step.discarded_norm;
        assert!(
            (actual.total - expected.total).abs() < 1e-13
                && (actual.by_max_bond_dim - expected.by_max_bond_dim).abs() < 1e-13,
            "{label}, step {:?}: {actual:?}, expected {expected:?}",
            step.region
        );
        values.truncate(rank);
    }
}

fn assert_known_tails_are_reported<T: TensorElement>(scalar: fn(f64, usize) -> T) {
    let branches = [
        vec![1.0, 0.5, 0.1, 1e-4],
        vec![2.0, 0.6, 0.04, 2e-5],
        vec![1.0, 0.3, 0.02, 1e-3],
    ];
    let cases = [
        ("nothing is cut", 0.0, None),
        ("the cutoff cuts", 1e-2, None),
        ("the cap equals the rank of the cutoff", 1e-2, Some(3)),
        ("the cap cuts", 0.0, Some(2)),
        ("both cut", 1e-2, Some(2)),
    ];
    // A chain and a branching tree, swept from the hub and from a leaf.
    for branch_count in [2, 3] {
        let weights = &branches[..branch_count];
        let exact = star(weights, scalar);
        for center in [0, 1] {
            for (case, cutoff, cap) in cases {
                let label = format!("{branch_count} branches, center {center}, {case}");
                let (truncated, report) = exact
                    .clone()
                    .truncate_with_report([center], options(cutoff, cap))
                    .unwrap();
                assert_steps_are_the_known_tails(&report, weights, cutoff, cap, &label);

                // The branches are independent, so here the squares add up exactly.
                let error = distance(&exact, &truncated);
                assert!(
                    (root_sum_of_squares(&report) - error).abs() < 1e-13,
                    "{label}: error {error}, steps {:?}",
                    report.steps
                );
                let bound = report.error_bound();
                assert!(bound.total >= error - 1e-13, "{label}: {bound:?} < {error}");
                let relative = report.relative_error_bound();
                let input_norm = report.input_norm.unwrap();
                assert!((relative.total * input_norm - bound.total).abs() < 1e-13);

                // The share of the cap is exactly zero unless the cap cut.
                let cap_cuts = cap == Some(2);
                assert_eq!(bound.by_max_bond_dim > 0.0, cap_cuts, "{label}: {bound:?}");
            }
        }
    }
}

#[test]
fn steps_report_the_known_singular_values_that_the_cutoff_and_the_cap_drop() {
    assert_known_tails_are_reported::<f64>(|value, _| value);
    assert_known_tails_are_reported::<Complex64>(|value, k| {
        Complex64::from_polar(value, 0.7 * k as f64)
    });
}

fn node_values<T: TensorElement>(tree: &Network) -> Vec<Vec<T>> {
    (0..tree.node_count())
        .map(|node| {
            let tensor = tree.tensor(tree.node_index(&node).unwrap()).unwrap();
            tensor.to_vec::<T>().unwrap()
        })
        .collect()
}

/// On random networks the steps do not decouple. The bound still holds, the
/// squares of the losses are the lost squared norm, and the truncated network is
/// the one of the plain function.
fn assert_random_networks_obey_the_bound<T>()
where
    T: RandomScalar + TensorElement + PartialEq + Debug,
{
    const CHAIN: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 4)];
    /// Node 1 has degree three.
    const TREE: [(usize, usize); 4] = [(0, 1), (1, 2), (1, 3), (3, 4)];

    let mut rng = ChaCha8Rng::seed_from_u64(1937);
    let sites: Vec<_> = fixed_indices(0, 5, 3)
        .into_iter()
        .map(|i| vec![i])
        .collect();
    for edges in [CHAIN, TREE] {
        let exact = network::<T>(&sites, &edges, &mut rng);
        for center in [0, 2] {
            for (cutoff, cap) in [(1e-1, None), (0.0, Some(2)), (1e-1, Some(1))] {
                let label = format!("{edges:?}, center {center}, cutoff {cutoff}, cap {cap:?}");
                let options = options(cutoff, cap);
                let input = || exact.clone();
                let session = on_session(|session| {
                    input().truncate_with_report_on_session([center], options, session)
                })
                .unwrap();
                let plain_session =
                    on_session(|session| input().truncate_on_session([center], options, session))
                        .unwrap();
                let eager = input().truncate_with_report([center], options).unwrap();
                let plain_eager = input().truncate([center], options).unwrap();
                for (route, (truncated, report), plain) in [
                    ("session", &session, &plain_session),
                    ("eager", &eager, &plain_eager),
                ] {
                    assert_eq!(
                        node_values::<T>(truncated),
                        node_values::<T>(plain),
                        "{label}, {route}: the report changed the network"
                    );
                    let input_norm = exact.to_dense().unwrap().norm().unwrap();
                    let output_norm = truncated.to_dense().unwrap().norm().unwrap();
                    let error = distance(&exact, truncated);
                    let bound = report.error_bound();
                    assert!(
                        (report.input_norm.unwrap() - input_norm).abs() <= 1e-12 * input_norm,
                        "{label}, {route}: input norm"
                    );
                    assert!(
                        bound.total >= error - 1e-12 * input_norm,
                        "{label}, {route}: bound {bound:?}, error {error}"
                    );
                    assert!(
                        bound.by_max_bond_dim <= bound.total * (1.0 + 1e-12),
                        "{label}, {route}: {bound:?}"
                    );
                    let lost = input_norm.powi(2) - output_norm.powi(2);
                    assert!(
                        (root_sum_of_squares(report).powi(2) - lost).abs()
                            <= 1e-12 * input_norm.powi(2),
                        "{label}, {route}: lost squared norm {lost}"
                    );
                    if cap.is_some() {
                        // More than one bond loses norm, so the sum is a real sum.
                        let cut = report
                            .steps
                            .iter()
                            .filter(|step| step.discarded_norm.by_max_bond_dim > 0.0);
                        assert!(cut.count() > 1, "{label}, {route}: {:?}", report.steps);
                        assert!(bound.total > error, "{label}, {route}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_bound_holds_on_random_networks_and_the_network_is_unchanged() {
    assert_random_networks_obey_the_bound::<f64>();
    assert_random_networks_obey_the_bound::<Complex64>();
}

/// On a tree swept from its middle, return visits and branches act on
/// overlapping parts, so the root of the sum of squares of the step losses is
/// not an upper bound on the Frobenius error. The plain sum is one.
#[test]
fn root_sum_of_squares_is_not_an_upper_bound() {
    const CHAIN: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 4)];
    let mut rng = ChaCha8Rng::seed_from_u64(1015);
    let sites: Vec<_> = fixed_indices(0, 5, 3)
        .into_iter()
        .map(|i| vec![i])
        .collect();
    let exact = network::<f64>(&sites, &CHAIN, &mut rng);
    let (truncated, report) = exact
        .clone()
        .truncate_with_report([2], options(0.0, Some(1)))
        .unwrap();

    let error = distance(&exact, &truncated);
    let rss = root_sum_of_squares(&report);
    let sum = report.error_bound().total;
    assert!(
        error > rss,
        "expected error ({error}) > RSS ({rss}), ratio = {}",
        error / rss
    );
    assert!(
        sum >= error,
        "expected sum ({sum}) >= error ({error}), ratio = {}",
        error / sum
    );
}

/// Node 0 has no site, so its SVD runs on singleton boundary axes.
#[test]
fn a_site_free_leaf_is_reported_without_a_loss() {
    let (site, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(3));
    let leaf = IdxTensor::from_dense(vec![bond.clone()], vec![1.0, 2.0, 3.0]).unwrap();
    let node = IdxTensor::from_dense(vec![bond, site], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let tree: Network = TreeTN::from_tensors(vec![leaf, node], vec![0, 1]).unwrap();

    let (truncated, report) = tree
        .truncate_with_report([0], options(1e-12, Some(1)))
        .unwrap();
    assert_eq!(truncated.link_dims(), vec![1]);
    assert_eq!(report.steps.len(), 2);
    assert_eq!(report.steps[0].region, [0, 1]);
    assert_eq!(report.steps[1].region, [1, 0]);
    // The network is the vector (14, 32).
    assert!((report.input_norm.unwrap() - 14.0_f64.hypot(32.0)).abs() < 1e-12);
    assert_eq!(report.error_bound(), DiscardedNorm::default());
}

#[test]
fn a_truncation_without_steps_reports_nothing() {
    let site = DynIndex::new_dyn(2);
    let tensor = IdxTensor::from_dense(vec![site], vec![3.0, 4.0]).unwrap();
    let single: Network = TreeTN::from_tensors(vec![tensor], vec![0]).unwrap();
    let chain = star::<f64>(&[vec![1.0, 0.5], vec![1.0, 0.5]], |value, _| value);
    for (tree, center) in [(single, vec![0]), (chain, vec![])] {
        let (truncated, report) = tree
            .clone()
            .truncate_with_report(center, options(0.0, Some(1)))
            .unwrap();
        assert_eq!(truncated.link_dims(), tree.link_dims());
        assert!(report.steps.is_empty());
        assert_eq!(report.input_norm, None);
        assert_eq!(report.error_bound(), DiscardedNorm::default());
        assert_eq!(report.relative_error_bound(), DiscardedNorm::default());
    }
}

#[test]
fn invalid_options_are_rejected_with_a_report_too() {
    let chain = star::<f64>(&[vec![1.0, 0.5], vec![1.0, 0.5]], |value, _| value);
    for invalid in [options(f64::NAN, None), options(0.0, Some(0))] {
        let input = || chain.clone();
        assert!(input().truncate_with_report([0], invalid).is_err());
        let refused =
            on_session(|session| input().truncate_with_report_on_session([0], invalid, session));
        assert!(refused.is_err());
    }
}
