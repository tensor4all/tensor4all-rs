//! `truncate` starts from the recorded gauge (#1879).

use std::sync::Arc;

use tensor4all_core::SvdTruncationPolicy;
use tensor4all_tensorbackend::{explicit::Session, CpuExecutionContext, ExecutionContext};

use super::*;
use crate::treetn::localupdate::{
    apply_local_update_sweep, LocalUpdateSweepPlan, SessionTruncateUpdater, TruncateUpdater,
};
use crate::TruncationOptions;

const NODES: usize = 12;
const RTOL: f64 = 1e-10;

type Tree = TreeTN<IdxTensor, usize>;

/// A degree-3 comb whose bonds are far larger than its exact ranks need.
fn canonical_comb(center: usize) -> Tree {
    random_tree(NODES, &comb_edges(), 5, 41)
        .canonicalize([center], CanonicalizationOptions::default())
        .unwrap()
}

fn one_thread_context() -> ExecutionContext {
    ExecutionContext::Cpu(Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    )))
}

fn options() -> TruncationOptions {
    TruncationOptions::default()
        .with_svd_policy(SvdTruncationPolicy::new(RTOL))
        .with_max_bond_dim(3)
}

fn assert_same_values(actual: &Tree, expected: &Tree) {
    for node in 0..NODES {
        assert_eq!(
            tensor_bits(actual, node).1,
            tensor_bits(expected, node).1,
            "node {node}: a sweep ran before the truncation"
        );
    }
}

/// On a network already canonical at the requested center, `truncate` is its
/// SVD sweep and nothing else, bit for bit.
#[test]
fn truncate_at_the_current_center_runs_only_the_svd_sweep() {
    let input = canonical_comb(1);
    let plan = LocalUpdateSweepPlan::from_treetn(&input, &1, 2).unwrap();
    let mut expected = input.clone();
    let mut updater = TruncateUpdater::new(Some(3), Some(SvdTruncationPolicy::new(RTOL)));
    apply_local_update_sweep(&mut expected, &plan, &mut updater).unwrap();

    let actual = input.clone().truncate([1], options()).unwrap();
    assert_same_values(&actual, &expected);
    assert_eq!(region(&actual), vec![1]);
    assert_eq!(actual.canonical_form(), Some(CanonicalForm::Unitary));
    assert_center_carries_norm(&actual, 1);
}

#[test]
fn truncate_on_session_at_the_current_center_runs_only_the_svd_sweep() {
    let mut backend = CpuBackend::with_threads(1).unwrap();
    let mut session = Session::new(backend.engine_mut());
    let input = canonical_comb(1);
    let plan = LocalUpdateSweepPlan::from_treetn(&input, &1, 2).unwrap();
    let mut expected = input.clone();
    let policy = Some(SvdTruncationPolicy::new(RTOL));
    let mut updater = SessionTruncateUpdater::new(Some(3), policy, &mut session);
    apply_local_update_sweep(&mut expected, &plan, &mut updater).unwrap();

    let actual = input
        .truncate_on_session([1], options(), &mut session)
        .unwrap();
    assert_same_values(&actual, &expected);
    assert_center_carries_norm(&actual, 1);
}

/// Moving the tensors into a context changes no value, so the gauge stays known.
#[test]
fn adoption_keeps_the_recorded_gauge() {
    let context = one_thread_context();
    let tree = canonical_comb(1);
    let mut adopted = tree.clone();
    adopted.adopt_into_in(&context).unwrap();
    assert_eq!(region(&adopted), vec![1]);
    assert_eq!(adopted.canonical_form(), Some(CanonicalForm::Unitary));
    for edge in comb_edges() {
        let index = bond(&tree, edge);
        assert!(tree.ortho_towards_for_index(&index).is_some());
        assert_eq!(
            adopted.ortho_towards_for_index(&index),
            tree.ortho_towards_for_index(&index)
        );
    }
}

/// Holds for a tree already bound to the context and for one that
/// `truncate_in` has to adopt first.
#[test]
fn truncate_in_at_the_current_center_runs_only_the_svd_sweep() {
    let context = one_thread_context();
    let unbound = canonical_comb(1);
    let mut bound = unbound.clone();
    for node in unbound.node_indices() {
        let tensor = unbound.tensor(node).unwrap().adopt_into(&context).unwrap();
        bound.replace_tensor_preserving_gauge(node, tensor).unwrap();
    }
    let plan = LocalUpdateSweepPlan::from_treetn(&bound, &1, 2).unwrap();
    let mut expected = bound.clone();
    let policy = Some(SvdTruncationPolicy::new(RTOL));
    let mut updater = TruncateUpdater::new_in(Some(3), policy, context.clone());
    apply_local_update_sweep(&mut expected, &plan, &mut updater).unwrap();

    for input in [bound, unbound] {
        let actual = input.truncate_in([1], options(), &context).unwrap();
        assert_same_values(&actual, &expected);
        assert_center_carries_norm(&actual, 1);
    }
}

/// Relative distance taken on host values, since the routes leave their results
/// in different execution contexts.
fn host_distance(a: &Tree, b: &Tree) -> f64 {
    let (a, b) = (a.to_dense().unwrap(), b.to_dense().unwrap());
    assert_eq!(a.external_indices(), b.external_indices());
    let a = a.dense_host_values::<f64>().unwrap();
    let b = b.dense_host_values::<f64>().unwrap();
    let norm = |values: &mut dyn Iterator<Item = f64>| values.map(|x| x * x).sum::<f64>().sqrt();
    norm(&mut a.iter().zip(&b).map(|(x, y)| x - y)) / norm(&mut a.iter().copied())
}

/// Every route, from the current center, another center, and no gauge at all,
/// gives a canonical result as accurate as after a full sweep.
#[test]
fn truncate_from_any_gauge_matches_a_full_sweep() {
    let context = one_thread_context();
    let ungauged = random_tree(NODES, &comb_edges(), 5, 41);
    for start in [Some(1), Some(9), None] {
        let input = start.map_or_else(|| ungauged.clone(), canonical_comb);
        let full = input
            .clone()
            .canonicalize([1], CanonicalizationOptions::forced())
            .unwrap()
            .truncate([1], options())
            .unwrap();
        let mut backend = CpuBackend::with_threads(1).unwrap();
        let mut session = Session::new(backend.engine_mut());
        for actual in [
            input.clone().truncate([1], options()).unwrap(),
            input.clone().truncate_in([1], options(), &context).unwrap(),
            input
                .clone()
                .truncate_on_session([1], options(), &mut session)
                .unwrap(),
        ] {
            assert_eq!(region(&actual), vec![1]);
            for edge in comb_edges() {
                assert_eq!(bond(&actual, edge).dim(), bond(&full, edge).dim());
            }
            let distance = host_distance(&full, &actual);
            assert!(distance < 1e-10, "start {start:?}: {distance:e}");
            assert_center_carries_norm(&actual, 1);
        }
    }
}
